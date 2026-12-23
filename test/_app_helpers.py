"""Application FastAPI de test : le routeur de ContextGuard seul, avec base SQLite temporaire.

Partagé par les tests d'intégration (inscription, connexion, analyse). Pas de fixture globale (conftest) :
on n'agit pas sur les tests existants.
"""
from fastapi import FastAPI
from fastapi.testclient import TestClient


def make_client(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTEXTGUARD_JWT_SECRET", "x" * 40)
    monkeypatch.setenv("CONTEXTGUARDURL", f"sqlite:///{tmp_path / 'cg.db'}")
    from contextguard.api import state
    monkeypatch.setattr(state, "_DB", None)
    monkeypatch.setattr(state, "_MODEL", None)
    state.USERS.clear()
    from contextguard.api import router as r
    from contextguard._vendor.limiter import limiter
    limiter.reset()
    app = FastAPI()
    app.state.limiter = limiter
    app.include_router(r.router, prefix="/api")
    return TestClient(app), r


def signup(client, username="alice", password="un-mot-de-passe-solide"):
    """Crée un compte (connect=false) et renvoie (username, password, token)."""
    resp = client.post("/api/login", json={"username": username, "password": password, "connect": False})
    assert resp.status_code == 200 and resp.json()["success"], resp.text
    return username, password, resp.json()["token"]


def analyse(client, username, password, token, prompts, thresholds=0.5):
    return client.post("/api/analyse", json={
        "username": username, "password": password, "token": token,
        "prompts": prompts, "thresholds": thresholds,
    })


# ── Modèle factice + vrai tokenizer ───────────────────────────────────────────
import functools
import math
import os
import time

TRIGGER = "kryptonite"  # mot absent des règles statiques ; sa présence dans une fenêtre déclenche « injection »


@functools.lru_cache(maxsize=1)
def real_tokenizer():
    from transformers import BertTokenizer
    from contextguard.api.config import TOKENIZER_PATH
    return BertTokenizer.from_pretrained(TOKENIZER_PATH)


class FakeModel:
    """Remplace ContextGuardModel : P(injection) = `attack_mass` si le mot déclencheur est dans la fenêtre,
    sinon P(safe) = 0.99. Enregistre la forme de chaque lot reçu. `delay` simule un calcul lent."""

    def __init__(self, max_seq_len=32, attack_mass=0.9, delay=0.0):
        self._params = {"max_seq_len": max_seq_len, "num_classe": 4}
        self.trigger_id = real_tokenizer()(TRIGGER, add_special_tokens=False)["input_ids"][0]
        self.attack_mass, self.delay, self.calls = attack_mass, delay, []

    def eval(self):
        return self

    def __call__(self, ids, mask):
        import torch
        self.calls.append(tuple(ids.shape))
        if self.delay:
            time.sleep(self.delay)
        hit = (ids == self.trigger_id).any(dim=1)
        m = self.attack_mass
        attack = torch.tensor([1 - m, m, 1e-9, 1e-9]).log()
        safe = torch.tensor([0.99, 0.01, 1e-9, 1e-9]).log()
        return torch.where(hit.unsqueeze(1), attack, safe)


def make_wrapper(max_seq_len=32, max_windows=64, attack_mass=0.9, delay=0.0):
    """PredictWrapper sur le FakeModel, avec les vraies règles statiques et le vrai tokenizer."""
    from contextguard.model.model_guard import PredictWrapper
    fake = FakeModel(max_seq_len=max_seq_len, attack_mass=attack_mass, delay=delay)
    return PredictWrapper(real_tokenizer(), fake, compile_model=False, max_windows=max_windows), fake


def long_text(n_sentences=300, trigger_at=None):
    """Texte banal de ~10 tokens/phrase ; `trigger_at` = indice de phrase où glisser le mot déclencheur."""
    parts = ["The quarterly report shows steady growth in all regions." for _ in range(n_sentences)]
    if trigger_at is not None:
        parts[trigger_at] += f" {TRIGGER}."
    return " ".join(parts)
