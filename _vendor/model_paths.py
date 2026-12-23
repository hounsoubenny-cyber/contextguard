#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 03:49:20 2026

@author: hounsousamuel
"""

"""
model_paths.py — résolution du dossier où un module persiste ses données (modèles entraînés,
datasets, caches de détection...), compatible avec un binaire compilé Nuitka --onefile.

POURQUOI
    Le motif historique `BASE_DIR = os.path.dirname(os.path.abspath(__file__))` suppose que
    __file__ pointe vers un endroit stable. Ce n'est vrai qu'en développement (le fichier .py
    est bien là où on l'a écrit). Une fois compilé en --onefile, __file__ pointe vers le dossier
    temporaire où Nuitka extrait le programme À CHAQUE LANCEMENT (recréé à chaque run, sauf
    --onefile-tempdir-spec -- et même alors ce dossier reste un cache du packer, pas un endroit
    fait pour qu'une appli y persiste ses propres données) : tout ce qu'on y écrit pour le
    retrouver plus tard peut disparaître au prochain démarrage, ou à la prochaine version.

COMMENT ÇA MARCHE
    resolve_data_dir(__file__, "sous/chemin") renvoie :
      - OBSIDIAN_MODELS_DIR/sous/chemin  si la variable d'env est définie (déploiement chez le
        client, dossier mis en place par install.sh) ;
      - <dossier du fichier appelant>/sous/chemin  sinon (développement local -- comportement
        identique à l'ancien BASE_DIR, pour ne rien casser en dev).
    Dans les deux cas, le dossier est créé s'il n'existe pas (comme le faisait l'ancien code).
    Si OBSIDIAN_MODELS_DIR est définie mais invalide (dossier absent), on lève ModelPathError
    plutôt que de retomber en silence sur __file__ : un déploiement mal configuré doit planter
    au démarrage, pas écrire discrètement dans un dossier temporaire que personne ne surveille.

MIGRATION -- cas simple (le chemin ne remonte jamais de dossier PARENT depuis BASE_DIR)
    Remplacer :
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        MODEL_DIR = os.path.join(BASE_DIR, "un", "sous", "chemin")
    par :
        MODEL_DIR = resolve_data_dir(__file__, os.path.join("un", "sous", "chemin"))

MIGRATION -- cas avec remontée de parents (BASE_DIR/../ml_model/models, pour rejoindre un
    dossier partagé entre plusieurs sous-modules) : NE PAS réutiliser ce chemin relatif tel
    quel. Une fois dans OBSIDIAN_MODELS_DIR (dossier dédié, mis en place par install.sh),
    remonter au-dessus n'a plus de sens -- et resolve_data_dir le refuse (ModelPathError). Il
    faut deux branches explicites, une par cas, avec models_dir_override() :
        if models_dir_override():
            MODEL_DIR = resolve_data_dir(__file__, "nom_du_module")
        else:
            MODEL_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "ml_model", "models"))
    Voir sandbox_ia/configs/ml_configs.py ou contextguard/api/config.py pour des exemples réels.
"""
import os
from pathlib import Path

ENV_VAR = "OBSIDIAN_MODELS_DIR"


class ModelPathError(Exception):
    """OBSIDIAN_MODELS_DIR est définie mais invalide, ou le nom demandé sort du dossier de base."""


def models_dir_override() -> str | None:
    """OBSIDIAN_MODELS_DIR nettoyée (espaces retirés) si définie et non vide, sinon None.

    À utiliser quand un module a besoin de DEUX chemins de résolution différents selon qu'on
    est en prod ou en dev (remontée de parents). Pour le cas simple (un seul chemin relatif,
    valable dans les deux cas), resolve_data_dir() suffit et appelle déjà ceci lui-même.
    """
    base = os.environ.get(ENV_VAR, "").strip()
    return base or None


def resolve_data_dir(module_file: str, name: str) -> str:
    """Dossier de données (créé s'il n'existe pas) pour le module appelant. Voir le docstring
    du fichier pour le détail ; `module_file` est toujours `__file__` du module appelant."""
    base = models_dir_override()

    if base is not None:
        base_resolved = Path(base).resolve()
        if not base_resolved.is_dir():
            raise ModelPathError(
                f"{ENV_VAR}={base!r} ne pointe vers aucun dossier existant "
                "(install.sh aurait dû le créer avant le premier démarrage)."
            )
        target = (base_resolved / name).resolve()
        if target != base_resolved and base_resolved not in target.parents:
            # `name` est toujours un littéral écrit par nous dans le code, jamais une entrée
            # utilisateur -- mais si un jour quelqu'un y met un ".." par erreur, mieux vaut
            # planter ici que d'écrire hors du dossier prévu.
            raise ModelPathError(f"nom de module invalide : {name!r} sort de {ENV_VAR}")
        path = str(target)
    else:
        path = os.path.join(os.path.dirname(os.path.abspath(module_file)), name)

    os.makedirs(path, exist_ok=True)
    return path
