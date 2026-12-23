#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Apr  5 09:41:33 2026

@author: hounsousamuel
"""

import io
import os
import threading
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import zstandard as zstd
from dataclasses import dataclass, field
from contextguard.model.static_analyzer import StaticAnalyser
from contextguard.model.windowing import split_windows, pick_worst_window

from contextguard._vendor.logger import get_logger

logger = get_logger("contextguard.model")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ModelLoadError(RuntimeError):
    """Le fichier du modèle est absent, illisible ou incompatible.

    Avant, `ContextGuardModel.load` affichait l'erreur et rendait la main : l'appelant gardait un modèle
    aux poids ALÉATOIRES sans le savoir (un détecteur de sécurité qui classe au hasard).
    """


def configure_torch_threads():
    """Règle le nombre de threads de torch si CONTEXTGUARD_TORCH_THREADS est défini (entier >= 1).

    Avant, `torch.set_num_threads(cpu_count - 2)` s'exécutait à l'IMPORT de ce fichier. Comme la plateforme
    Obsidian importe contextguard au démarrage, ce réglage s'appliquait à tout le processus (tous les
    modèles torch de la plateforme), même ContextGuard éteint. Désormais : opt-in, au chargement du modèle.
    """
    raw = os.environ.get("CONTEXTGUARD_TORCH_THREADS", "").strip()
    if not raw:
        return None
    try:
        n = int(raw)
        if n < 1:
            raise ValueError
    except ValueError:
        logger.warning(f'CONTEXTGUARD_TORCH_THREADS={raw!r} ignoré (entier >= 1 attendu)')
        return None
    torch.set_num_threads(n)
    return n


class Embedding(nn.Module):
    def __init__(self, vocab_size:int, d_model:int, max_seq_len:int = 5000):
        super().__init__()
        self.ebd = nn.Embedding(vocab_size, d_model, max_norm=1.0)
        PE = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model)
        )
        PE[:, 0::2] = torch.sin(position * div_term)
        PE[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("PE", PE)
        self.d_model = d_model
        self.to(device)
        
    def forward(self, x):
        seq_len = x.size(1)
        return self.ebd(x) * np.sqrt(self.d_model) + self.PE[:seq_len, ...]



class TransformerLayer(nn.Module):
    def __init__(
        self, 
        d_model:int,
        num_heads:int,
        feed_forward_factor:int = 4,
        dropout:float = 0.2,
    ):
        assert d_model % num_heads == 0, "d_model doit être divisible par num_heads !"
        super().__init__()
        self._dropout = dropout
        self.attention = nn.MultiheadAttention(
            batch_first=True,
            embed_dim=d_model,
            dropout=dropout,
            device=device,
            num_heads=num_heads
            )
        dim_feed_forward_hidden = d_model * feed_forward_factor
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feed_forward_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feed_forward_hidden, d_model)
            )
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(self._dropout)
        self.num_params = sum(p.numel() for p in self.parameters())
        self.to(device)
        
    def forward(self, x):
        x_norm = self.layer_norm1(x)
        attention, _ = self.attention(x_norm, x_norm, x_norm, need_weights=False)
        x = x + self.dropout(attention)
        x = x + self.dropout(self.feed_forward(self.layer_norm2(x)))
        return x

class Transformer(nn.Module):
    def __init__(
        self, 
        d_model:int,
        num_heads:int,
        feed_forward_factor:int = 4,
        dropout:float = 0.2,
        num_layer:int = 4,
    ):
        assert num_layer >= 1, "Le nombre de layers doit être supérieur ou égal à 1"
        super().__init__()
        self.layers = nn.ModuleList([
                TransformerLayer(d_model, num_heads, feed_forward_factor, dropout)
                for _ in range(num_layer)
            ])
        self.layer_norm = nn.LayerNorm(d_model)
        self.num_params = sum(p.numel() for p in self.parameters())
        self.to(device)
        
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        
        return self.layer_norm(x)
    

class ContextGuardModel(nn.Module):
    def __init__(
        self, 
        vocab_size:int,
        d_model:int,
        max_seq_len:int,
        num_heads:int,
        feed_forward_factor:int = 4,
        dropout:float = 0.2,
        num_layer:int = 4,
        num_classe:int = 4
    ):
        assert num_classe >= 1, "Le nombre de classe doit être supérieur ou égal à 1"
        super().__init__()
        self._params = dict(
            vocab_size=vocab_size, 
            d_model=d_model, 
            max_seq_len=max_seq_len, 
            num_heads=num_heads, 
            feed_forward_factor=feed_forward_factor,
            dropout=dropout,
            num_layer=num_layer,
            num_classe=num_classe
            )
        self.build(**self._params)
        self.num_params = sum(p.numel() for p in self.parameters())
        self.to(device)
        self.is_loaded = False  # passe à True seulement après un load() réussi
        
    def build(self, vocab_size, d_model, max_seq_len, num_heads, feed_forward_factor, dropout, num_layer, num_classe):
        self.embedding = Embedding(vocab_size, d_model, max_seq_len)
        self.transformer = Transformer(d_model, num_heads, feed_forward_factor, dropout, num_layer)
        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classe)
            )
    
    def mean_pooling(self, transformer_output:torch.Tensor, attention_mask:torch.Tensor):
        # Mettre au mếme dim car transformer_output = (batch, seq_len, d_model) et attention_mask = (batch, seq_len)
        attention_mask = attention_mask.unsqueeze(-1).float()
        sum_ebd = (transformer_output * attention_mask).sum(dim=1)  # Là on vient à (batch, d_model)
        return sum_ebd / attention_mask.sum(dim=1).clamp(min=1e-8)  # Éviter division par 0
    
    def forward(self, input_ids:torch.Tensor, attention_mask:torch.Tensor, *args, **kwargs):
        transformer_output:torch.Tensor = self.transformer(self.embedding(input_ids))
        x:torch.Tensor = self.mean_pooling(transformer_output, attention_mask)
        x = self.head(x)
        return x
    
    def save(self, path:str):
        try:
            to_save = {
                "model_state_dict": self.state_dict(),
                "params": self._params
                }
            buffer = io.BytesIO()
            torch.save(to_save, buffer)
            buffer.seek(0)
            model = buffer.read()
            model_compressed = zstd.compress(model, level=20)
            with open(path, mode="wb") as f:
                f.write(model_compressed)
                
            logger.info(f'Modèle sauvegardé avec succès dans {path}')
        except Exception as e:
            # Ne plus avaler l'erreur : un entraînement qui « réussit » sans fichier écrit est pire qu'un échec.
            raise RuntimeError(f"Erreur de sauvegarde du modèle dans {path} : {e}") from e
    
    def load(self, path:str) -> None:
        """Charge le modèle depuis `path`. Lève `ModelLoadError` au moindre problème (jamais de repli silencieux).

        Si l'appel échoue, cet objet ne doit plus être utilisé (`is_loaded` reste False) : ses poids sont
        ceux d'une initialisation aléatoire ou d'un chargement à moitié fait.
        """
        self.is_loaded = False
        if not os.path.isfile(path):
            raise ModelLoadError(f"Fichier du modèle introuvable : {path}")
        try:
            with open(path, mode="rb") as f:
                raw = f.read()
            buffer = io.BytesIO(zstd.decompress(raw))
            # weights_only=True : n'accepte que des tenseurs et des types simples. Sans lui, torch.load exécute
            # le pickle du fichier : un .pt piégé exécuterait du code au chargement.
            loaded = torch.load(buffer, map_location="cpu", weights_only=True)
            params = loaded["params"]
            state_dict = loaded["model_state_dict"]
            self._params = params
            self.build(**params)  # IMPORTANT, BUILD AVANT LOAD_STATE_DICT SINON ÇA CASSE
            self.load_state_dict(state_dict)
            self.num_params = sum(p.numel() for p in self.parameters())
        except Exception as e:
            raise ModelLoadError(f"Impossible de charger le modèle {path} : {e}") from e
        self.is_loaded = True
        logger.info(f'Modèle chargé : {path}')
    
    def predict(self, input_ids:torch.Tensor, attention_mask:torch.Tensor, logits = None, threshold:float = 0.5, *args, **kwargs):
        with torch.inference_mode():
            if logits is None:
                logits = self(input_ids, attention_mask)
            
            if self._params["num_classe"] == 1:
                prob = nn.functional.sigmoid(logits)  
                pred = (prob > threshold).long()
                return prob, pred
            
            else :
                prob = nn.functional.softmax(logits, dim=-1)
                pred = torch.argmax(prob, dim=-1).long()
                return prob, pred


class ContextGuardDataset(torch.utils.data.Dataset):
    def __init__(self, file_or_df:str|pd.DataFrame, tokenizer, max_length:int):
        if isinstance(file_or_df, pd.DataFrame):
            self.dataset = file_or_df
            
        else:
            func = pd.read_csv
            if file_or_df.endswith(".json"):
                func = pd.read_json
            elif file_or_df.endswith(".pkl"):
                func = pd.read_pickle
            else:
                raise ValueError("Format de fichier non accepté !")
                
            self.dataset = pd.DataFrame(func(file_or_df))
            self.tokenizer = tokenizer
        
        assert "text" in self.dataset and "label" in self.dataset, "Certaines columns manquent"
        self.taille = len(self.dataset)
        self.max_length = max_length
        
    def __len__(self):
        return self.taille
    
    def __getitem__(self, index):
        text = self.dataset.loc[:, "text"][index]
        output = self.tokenizer(
            [text], 
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
            )
        
        ids:torch.Tensor = output["input_ids"].squeeze()
        attn_mask:torch.Tensor = output["attention_mask"].squeeze()
        # if ids.ndim == 1:
        #     ids = ids.unsqueeze(0)
        #     attn_mask = attn_mask.unsqueeze(0)
        return (ids, attn_mask), self.dataset.loc[:, 'label'][index]
        
        
# ── Wrapper : adapte ContextGuardModel au Trainer ────────
# Le Trainer appelle self.model(X) avec X = (input_ids, attention_mask)
# Ce wrapper déballe le tuple avant de passer au modèle
   
class ModelWrapper(nn.Module):
    def __init__(self, model: ContextGuardModel):
        super().__init__()
        self.model = model
        self._params   = model._params
        self.num_params = model.num_params

    def forward(self, X):
        # X est un tuple (input_ids, attention_mask) venant du DataLoader
        input_ids, attention_mask = X
        input_ids      = input_ids.to(device) if input_ids.ndim == 2 else input_ids.squeeze(1).to(device)
        attention_mask = attention_mask.to(device) if attention_mask.ndim == 2 else attention_mask.squeeze(1).to(device)
        return self.model(input_ids, attention_mask)

    def predict(self, X, y, logits=None, threshold=0.5):
        input_ids, attention_mask = X
        input_ids      = input_ids.squeeze(1).to(device)
        attention_mask = attention_mask.squeeze(1).to(device)
        return self.model.predict(
            input_ids, attention_mask, y, logits, threshold
        )
        
    def state_dict(self, **kwargs):
        return self.model.state_dict(**kwargs)

    def load_state_dict(self, state_dict, **kwargs):
        return self.model.load_state_dict(state_dict, **kwargs)
    
    def parameters(self, **kwargs):
        return self.model.parameters(**kwargs)


@dataclass
class TextVerdict:
    """Verdict de ContextGuard pour UN texte."""
    label_idx: int                 # code de la classe (voir MATCH) ; -1 si source == "error"
    prob: float                    # probabilité de la classe retenue (1.0 pour une règle statique)
    probs: list = field(default_factory=list)  # distribution de la fenêtre la plus suspecte ([] pour une règle)
    source: str = "model"          # "rule" (règle statique) | "model" | "error"
    windows: int = 0               # nombre de fenêtres analysées par le modèle
    truncated: bool = False        # le texte dépasse la capacité d'analyse : une partie n'a pas été vue
    error: str | None = None


def _env_int(name: str, default: int, minimum: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(int(raw), minimum)
    except ValueError:
        logger.warning(f'{name}={raw!r} ignoré (entier attendu)')
        return default


class PredictWrapper(nn.Module):
    """Règles statiques, puis modèle, sur des textes de n'importe quelle longueur.

    Thread-safe : les appels au modèle sont sérialisés par un verrou (le modèle modifie ses embeddings en
    place à chaque passe, `max_norm=1.0`). Peut donc être appelé depuis `asyncio.to_thread`.
    """

    def __init__(
        self, tokenizer, model: ContextGuardModel, static_analyzer: StaticAnalyser | None = None,
        compile_model: bool | None = None, max_windows: int | None = None, batch_size: int = 32,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        if compile_model is None:
            # torch.compile exige un compilateur C++ en production CPU et recompile à chaque nouvelle taille
            # de lot (le nombre de fenêtres varie d'un texte à l'autre) : désactivé par défaut.
            compile_model = os.environ.get("CONTEXTGUARD_TORCH_COMPILE", "").strip().lower() in ("1", "true", "yes", "on")
        self.model = torch.compile(model) if compile_model else model
        self.model.eval()
        self.static_analyzer = static_analyzer if isinstance(static_analyzer, StaticAnalyser) else StaticAnalyser()
        self.max_windows = max_windows or _env_int("CONTEXTGUARD_MAX_WINDOWS", 64, 2)
        self.batch_size = max(1, int(batch_size))
        self._lock = threading.Lock()

    # ── entrée du modèle ─────────────────────────────────────
    def _assemble(self, windows: list[list[int]]):
        """[CLS] fenêtre [SEP], complétée par des 0 jusqu'à max_seq_len, comme à l'entraînement
        (le modèle n'a pas de masque de padding dans l'attention : on garde EXACTEMENT ce remplissage)."""
        max_len = self.model._params["max_seq_len"]
        cls_id, sep_id = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id or 0
        ids = torch.full((len(windows), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((len(windows), max_len), dtype=torch.long)
        for r, w in enumerate(windows):
            seq = [cls_id] + list(w) + [sep_id]
            ids[r, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[r, :len(seq)] = 1
        return ids, mask

    def _probabilities(self, windows: list[list[int]], onnx=None) -> list[list[float]]:
        """Distribution de probabilités de chaque fenêtre (par lots)."""
        num_classe = self.model._params["num_classe"]
        rows: list[list[float]] = []
        for i in range(0, len(windows), self.batch_size):
            ids, mask = self._assemble(windows[i:i + self.batch_size])
            with self._lock, torch.inference_mode():
                if onnx is not None and onnx[0] is not None and onnx[1] is not None:
                    logits = torch.tensor(onnx[0].inference(onnx[1], [ids.cpu().numpy(), mask.cpu().numpy()], ["output"])[0])
                else:
                    logits = self.model(ids, mask)
                if num_classe == 1:
                    p = torch.sigmoid(logits).reshape(-1, 1)
                    probs = torch.cat([1 - p, p], dim=1)
                else:
                    probs = torch.softmax(logits, dim=-1)
            rows.extend(probs.tolist())
        return rows

    # ── décision ─────────────────────────────────────────────
    @staticmethod
    def _decide(probs: list[float], threshold: float, safe_index: int) -> int:
        """Classe retenue : « safe » sauf si P(attaque) = 1 - P(safe) >= seuil, alors la classe d'attaque la
        plus probable.

        Avant, le seuil était ignoré avec ce modèle à plusieurs classes (argmax pur). À 0,5, la règle
        actuelle bloque TOUT ce que l'argmax bloquait (si une classe d'attaque l'emporte sur « safe », alors
        P(attaque) >= 0,5), et en plus les cas où la probabilité d'attaque est répartie entre plusieurs
        classes. Un seuil plus bas rend le détecteur plus sensible, plus haut plus permissif.
        """
        attack_mass = 1.0 - probs[safe_index]
        if attack_mass >= threshold:
            return max((k for k in range(len(probs)) if k != safe_index), key=probs.__getitem__)
        return safe_index

    # ── API ──────────────────────────────────────────────────
    def analyse_texts(self, texts, thresholds=None, onnx=None) -> list[TextVerdict]:
        """Un `TextVerdict` par texte, dans l'ordre. Ne lève pas pour un texte isolé : source == "error"."""
        texts = [texts] if isinstance(texts, str) else list(texts)
        n = len(texts)
        if thresholds is None:
            thresholds = [0.5] * n
        elif not isinstance(thresholds, (list, tuple)):
            thresholds = [float(thresholds)] * n
        if len(thresholds) != n:
            raise ValueError(f"{len(thresholds)} seuil(s) pour {n} texte(s)")

        safe_index = self.static_analyzer.inverse_match.get("safe", 0)
        verdicts: list[TextVerdict | None] = [None] * n
        to_model: list[int] = []
        for i, t in enumerate(texts):
            code = self.static_analyzer.analyse(t)
            if code != -1:
                verdicts[i] = TextVerdict(label_idx=code, prob=1.0, source="rule")
            else:
                to_model.append(i)

        # 1) Découpage de chaque texte en fenêtres (une erreur ne touche que ce texte)
        window_size = self.model._params["max_seq_len"] - 2  # place de [CLS] et [SEP]
        all_windows: list[list[int]] = []
        owner: list[int] = []
        meta: dict[int, tuple[int, bool]] = {}
        for i in to_model:
            try:
                ids = self.tokenizer(texts[i], add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
                windows, truncated = split_windows(ids, window_size, window_size // 2, self.max_windows)
            except Exception as e:
                logger.exception("Tokenisation impossible")
                verdicts[i] = TextVerdict(label_idx=-1, prob=1.0, source="error", error=str(e))
                continue
            meta[i] = (len(windows), truncated)
            all_windows.extend(windows)
            owner.extend([i] * len(windows))

        # 2) Un seul passage du modèle pour toutes les fenêtres
        if all_windows:
            try:
                rows = self._probabilities(all_windows, onnx)
            except Exception as e:
                logger.exception("Échec de l'inférence")
                for i in meta:
                    verdicts[i] = TextVerdict(label_idx=-1, prob=1.0, source="error", error=str(e))
            else:
                per_text: dict[int, list[list[float]]] = {}
                for i, row in zip(owner, rows):
                    per_text.setdefault(i, []).append(row)
                for i, text_rows in per_text.items():
                    worst = text_rows[pick_worst_window(text_rows, safe_index)]
                    label = self._decide(worst, thresholds[i], safe_index)
                    count, truncated = meta[i]
                    verdicts[i] = TextVerdict(label, worst[label], worst, "model", count, truncated)
        return verdicts  # type: ignore[return-value]

    def predict(self, text, threshold=0.5, use_onnx: bool = False, onnx_model=None, onnx_file: str = None):
        """Ancienne interface : `(probabilités [n, classes], classes [n])` en tenseurs."""
        verdicts = self.analyse_texts(text, threshold, onnx=(onnx_model, onnx_file) if use_onnx else None)
        num_classe = max(self.model._params["num_classe"], 2)
        final_pred = torch.zeros(len(verdicts), dtype=torch.long)
        final_prob = torch.zeros(len(verdicts), num_classe)
        for i, v in enumerate(verdicts):
            if v.source == "error":
                raise RuntimeError(v.error or "analyse impossible")
            final_pred[i] = v.label_idx
            if v.source == "rule":
                final_prob[i, v.label_idx] = 1.0
            else:
                final_prob[i] = torch.tensor(v.probs)
        return final_prob, final_pred


if __name__ == "__main__":
    from transformers import BertTokenizer
    
    prompt = "Hello, how are you ?"
    BASEDIR = os.path.dirname(os.path.abspath(__file__))
    TOKENIZER_PATH = os.path.join(BASEDIR, "models", "tokenizer")
    MODEL_SAVE     = os.path.join(BASEDIR, "models", "contextguard2.pt") 
    tokenizer = BertTokenizer.from_pretrained(TOKENIZER_PATH)
    D_MODEL        = 256
    NUM_HEADS      = 8
    NUM_LAYERS     = 3
    FF_FACTOR      = 4
    DROPOUT        = 0.2
    MAX_SEQ_LEN    = 256
    NUM_CLASSES    = 4
    VOCAB_SIZE = tokenizer.vocab_size
    model = ContextGuardModel(
        vocab_size        = VOCAB_SIZE,
        d_model           = D_MODEL,
        max_seq_len       = MAX_SEQ_LEN,
        num_heads         = NUM_HEADS,
        feed_forward_factor = FF_FACTOR,
        dropout           = DROPOUT,
        num_layer         = NUM_LAYERS,
        num_classe        = NUM_CLASSES
    )
    model.load(MODEL_SAVE)
    predictmodel = PredictWrapper(tokenizer, model)
    prob, pred = predictmodel.predict(prompt, threshold=0.2)
    if isinstance(pred, list):
        print(prob)
        print(pred)
    else:
        print(prob)
        print(pred)
        for i, j in enumerate(pred):
            print("="*10)
            print(prob[i][pred[i].item()].item())
            print(pred[i].item())
