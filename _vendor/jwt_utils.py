#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 19 20:13:28 2026

@author: hounsousamuel
"""


import time
from jose import jwt
from fastapi import HTTPException, status
from datetime import datetime, timedelta, timezone

DEFAULT_REFRESH_GRACE_SECONDS = 300      # un token expiré depuis moins de 5 min peut encore être rafraîchi
DEFAULT_MAX_SESSION_SECONDS = 12 * 3600  # une session (login -> dernier refresh) ne dépasse jamais 12 h


def create_token(data:dict, key:bytes|str, exp: int, not_before: int, algorithm: str = None, auth_time: int | None = None):
    try:
        iat = datetime.now(tz=timezone.utc)
        jwt_data = {
            "sub": data["username"],
            "auth_time": int(auth_time if auth_time is not None else time.time()),   # instant du VRAI login, recopié au refresh
            "iat": iat,
            "exp": iat + timedelta(minutes=exp), 
            "nbf": iat - timedelta(seconds=not_before)
            }
        token = jwt.encode(jwt_data, key=key, algorithm=algorithm or jwt.ALGORITHMS.HS256)
        return token
    except Exception as e:
        print("Erreur dans la création du token jwt :", str(e))

def verify_token(token:str, key:bytes|str, verify_exp:bool = True, algorithm: str = None):
    try:
        decoded = jwt.decode(
            token, key, 
            algorithms=[algorithm or jwt.ALGORITHMS.HS256], 
            options={
            'verify_exp': verify_exp,
            }
        )
        return decoded["sub"]
    
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="TOKEN_EXPIRED",
            headers={"WWW-Authenticate": "Bearer"}
        )
        
    except jwt.JWTError as e:
        print('Erreur jwt: ', type(e).__name__, ": ", str(e))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token invlide",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    except Exception as e:
        print('Erreur : ', type(e).__name__, ": ", str(e))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Erreur générale !",
            headers={"WWW-Authenticate": "Bearer"}
            )
        
def verify_token_for_refresh(token: str, key: bytes | str,
                             grace_seconds: float = DEFAULT_REFRESH_GRACE_SECONDS,
                             max_session_seconds: float = DEFAULT_MAX_SESSION_SECONDS,
                             algorithm: str = None) -> dict:
    """
    Valide un token pour un REFRESH et retourne ses claims (dict).

    Remplace l'ancien `verify_token(..., verify_exp=False)`, qui acceptait n'importe quel vieux token, même
    expiré depuis des mois (donc une chaîne de refresh éternelle avec un token volé). Ici :
      - signature valide ;
      - expiré depuis au plus `grace_seconds` (401 TOKEN_EXPIRED au-delà) ;
      - session (auth_time, ou iat pour un ancien token) de moins de `max_session_seconds` (401 SESSION_TOO_OLD).
    """
    try:
        claims = jwt.decode(token, key, algorithms=[algorithm or jwt.ALGORITHMS.HS256],
                            options={"leeway": grace_seconds})
        claims["sub"]
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="TOKEN_EXPIRED",
                            headers={"WWW-Authenticate": "Bearer"})
    except (jwt.JWTError, KeyError):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token invalide",
                            headers={"WWW-Authenticate": "Bearer"})
    started = float(claims.get("auth_time", claims.get("iat", 0)))
    if time.time() - started > max_session_seconds:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="SESSION_TOO_OLD",
                            headers={"WWW-Authenticate": "Bearer"})
    return claims


if __name__ == "__main__":
    token = jwt.encode({'a': 'b'}, 'secret'.encode(), algorithm='HS256')
    print(token)
    data = jwt.decode(token, "secret")
    print(data)