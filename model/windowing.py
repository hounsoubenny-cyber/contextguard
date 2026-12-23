"""Découpage d'un texte long en fenêtres de tokens, et choix de la fenêtre la plus suspecte.

Pur Python (aucune dépendance à torch) : testable seul.

Pourquoi : le modèle ne voit que `max_seq_len` tokens. Avant, tout ce qui dépassait était coupé : une
injection ajoutée à la fin d'un long texte n'était jamais vue. On découpe donc en fenêtres qui se
chevauchent, on note chacune, et on retient la plus suspecte.
"""
from __future__ import annotations


def window_starts(n_tokens: int, window: int, stride: int) -> list[int]:
    """Indices de départ des fenêtres de `window` tokens, espacées de `stride`.

    - Un texte qui tient dans une fenêtre donne une seule fenêtre.
    - La dernière fenêtre est alignée sur la FIN du texte : la queue est toujours couverte.
    - Avec `stride = window // 2`, toute suite de tokens de longueur <= stride + 1 est entièrement
      contenue dans au moins une fenêtre (une phrase d'attaque n'est jamais « coupée en deux »).
    """
    if window < 1 or stride < 1:
        raise ValueError("window et stride doivent être >= 1")
    if n_tokens <= window:
        return [0]
    last = n_tokens - window
    starts = list(range(0, last, stride))
    starts.append(last)
    return starts


def split_windows(ids: list[int], window: int, stride: int | None = None, max_windows: int = 64):
    """Découpe `ids` en fenêtres. Renvoie `(fenêtres, tronqué)`.

    Si le texte demande plus de `max_windows` fenêtres, on garde les premières et la DERNIÈRE, et on le
    signale (`tronqué = True`) : une partie du milieu n'a pas été analysée. Le coût reste borné.
    """
    if max_windows < 2:
        raise ValueError("max_windows doit être >= 2")
    stride = stride or max(1, window // 2)
    starts = window_starts(len(ids), window, stride)
    truncated = False
    if len(starts) > max_windows:
        starts = starts[: max_windows - 1] + [starts[-1]]
        truncated = True
    return [ids[s:s + window] for s in starts], truncated


def pick_worst_window(probs: list[list[float]], safe_index: int = 0) -> int:
    """Index de la fenêtre la plus suspecte : celle où la probabilité « safe » est la plus basse."""
    return min(range(len(probs)), key=lambda i: probs[i][safe_index])
