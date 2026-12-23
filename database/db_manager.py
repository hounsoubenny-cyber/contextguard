#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 07:40:48 2026

@author: hounsousamuel
"""

import sys, os
sys.path.insert(1, os.path.dirname(os.path.abspath(os.path.join(__file__, ".."))))
from sqlalchemy import delete, inspect, text
from sqlalchemy.dialects import postgresql, sqlite
from sqlmodel import (
    SQLModel, create_engine, 
    select, Field, Session
    )
from typing import Optional
from datetime import datetime, timezone
from dotenv import load_dotenv
import bcrypt
from contextguard._vendor.logger import get_logger

logger = get_logger("contextguard")

class User(SQLModel, table=True):
    __table_args__ = {"extend_existing": True}
    id: Optional[int] = Field(default=None, primary_key=True, description="User ID")
    username: str = Field(default_factory=str)
    password: bytes = Field(default_factory=bytes)
    salt: str = Field(
        default="",
        description="Salt bcrypt — sert UNIQUEMENT à dériver la clé Fernet. "
                    "N'est plus utilisé comme clé de signature JWT.",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class LabelCount(SQLModel, table=True):
    """Nombre d'analyses par utilisateur et par label. Aucun prompt n'est conservé."""
    __table_args__ = {"extend_existing": True}
    user_id: int = Field(primary_key=True)
    label: str = Field(primary_key=True)
    count: int = 0

class DBManager:
    def __init__(self):
        # Lue ICI et non à l'import de la classe : sinon la plateforme Obsidian (qui importe contextguard
        # au démarrage) ne démarrait pas sans cette variable, même avec un plan sans ContextGuard.
        load_dotenv()
        self.SQLURI = os.getenv("CONTEXTGUARDURL")
        if not self.SQLURI:
            raise ValueError("Url sqlite non trouvée ! (variable d'environnement CONTEXTGUARDURL)")
        self.engine = create_engine(self.SQLURI)
        SQLModel.metadata.create_all(self.engine)
        self._purge_old_history()
        self._add_missing_salts()
    
    def _add_missing_salts(self) -> None:
        """Les bases créées avant le salt côté serveur n'ont pas la colonne : sans elle, plus aucune connexion."""
        if any(c["name"] == "salt" for c in inspect(self.engine).get_columns("user")):
            return
        with self.engine.begin() as conn:
            conn.execute(text("ALTER TABLE \"user\" ADD COLUMN salt VARCHAR NOT NULL DEFAULT ''"))
            for (user_id,) in conn.execute(text('SELECT id FROM "user"')).fetchall():
                conn.execute(text('UPDATE "user" SET salt = :s WHERE id = :i'), {"s": bcrypt.gensalt().decode(), "i": user_id})

    def _purge_old_history(self) -> None:
        """Les anciennes bases gardaient les prompts en clair dans user.history : la colonne est supprimée,
        puis le fichier SQLite est réécrit (VACUUM), sinon le texte resterait lisible dans les pages libres."""
        def has_column() -> bool:
            return any(c["name"] == "history" for c in inspect(self.engine).get_columns("user"))

        if not has_column():
            return
        try:
            with self.engine.begin() as conn:
                conn.execute(text('ALTER TABLE "user" DROP COLUMN history'))
        except Exception:
            if has_column():  # sinon un autre processus vient de le faire
                raise
        if self.engine.dialect.name == "sqlite":
            with self.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
                conn.execute(text("VACUUM"))
    
    def add_user(self, *args, **kwargs) -> dict[str, str|bool]:
        result = {
            "error": "",
            "success": False,
            "id": ""
        }
        # print(kwargs)
        # user = User(**kwargs)
        # input(user)
        with Session(self.engine) as session:
            try:
                user = User(**kwargs)
                session.add(user)
                session.commit()
                session.refresh(user)
                result["id"] = user.id
                result["success"] = True
                return result
            except Exception as e:
                logger.error("Erreur survenue dans l'ajout de l'user :", str(e))
                result["error"] = str(e)
                session.rollback()
                return result
    
    def get_user_by_id(self, id:str) -> dict:
        result = {
            "user": None,
            "success": False,
            "error": ""
            }
        with Session(self.engine) as session:
            try:
                user = session.get(User, id)
                if user:
                    result["user"] = user
                result["success"] = True
                return result
            except Exception as e:
                logger.error("Erreur survenue dans la recherche de l'user avec id", id, "erreur :", str(e))
                result["error"] = str(e)
                return result
    
    def get_user_by_name(self, name:str) -> dict:
        result = {
            "user": [],
            "success": False,
            "error": ""
            }
        with Session(self.engine) as session:
            try:
                query = select(User).where(User.username == name)
                users = list(session.exec(query).all())
                if users:
                    result["user"] = users
                result["success"] = True
                return result
            except Exception as e:
                logger.error("Erreur survenue dans la recherche de l'user par nom:", str(e))
                result["error"] = str(e)
                return result
    
    def delete_user_by_id(self, id:str) -> dict:
        result = {
            "success": False,
            "error": ""
            }
        with Session(self.engine) as session:
            try:
                user = session.get(User, id)
                if user:
                    session.exec(delete(LabelCount).where(LabelCount.user_id == user.id))
                    session.delete(user)
                    session.commit()
                result["success"] = True
                return result
            except Exception as e:
                logger.error("Erreur survenue dans la suppression de l'user avec id", id, "erreur :", str(e))
                result["error"] = str(e)
                session.rollback()
                return result
    
    def delete_user_by_name(self, name:str, all:bool = False) -> dict:
        result = {
            "success": False,
            "error": ""
            }
        with Session(self.engine) as session:
            try:
                query = select(User).where(User.username == name)
                users = list(session.exec(query).all())
                if users:
                    for user in (users if all else users[:1]):
                        session.exec(delete(LabelCount).where(LabelCount.user_id == user.id))
                        session.delete(user)
                    session.commit()
                result["success"] = True
                return result
            except Exception as e:
                logger.error("Erreur survenue dans la suppression de l'user par nom:", str(e))
                session.rollback()
                result["error"] = str(e)
                return result
    
    def add_label_counts(self, user_id: int, counts: dict) -> dict:
        """Incrémente les compteurs en une instruction SQL : pas de lecture puis réécriture, donc deux
        requêtes simultanées ne peuvent pas se faire perdre des analyses."""
        result = {
            "success": False,
            "error": ""
            }
        dialect = postgresql if self.engine.dialect.name == "postgresql" else sqlite
        with Session(self.engine) as session:
            try:
                for label, n in counts.items():
                    query = dialect.insert(LabelCount).values(user_id=user_id, label=label, count=n)
                    session.exec(query.on_conflict_do_update(
                        index_elements=["user_id", "label"],
                        set_={"count": LabelCount.__table__.c.count + query.excluded.count},
                    ))
                session.commit()
                result["success"] = True
                return result
            except Exception as e:
                logger.error("Erreur survenue dans la mise à jour des compteurs :", str(e))
                result["error"] = str(e)
                session.rollback()
                return result
    
    def get_label_counts(self, user_id: int) -> dict[str, int]:
        with Session(self.engine) as session:
            query = select(LabelCount).where(LabelCount.user_id == user_id)
            return {row.label: row.count for row in session.exec(query).all()}

    
if __name__ == "__main__":
    dbm = DBManager()

    print(dbm.add_user(username="Samuel", password="16".encode()) )
    print(dbm.add_user(username="sam", password="15".encode()))
    print(dbm.add_user(username="sam", password="10".encode()))
    # try:
    #     print(dbm.add_user(None, 19))
    # except Exception as e:
    #     print(e)

    # try:
    #     print(dbm.add_user("ben", -1))
    # except Exception as e:
    #     print(e)

    print(dbm.get_user_by_name("sam"))
    # dbm.engine.clear_compiled_cache()
    print(dbm.get_user_by_name("sam"))
    
