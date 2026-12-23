"""Un modèle absent, corrompu ou incompatible doit FAIRE ÉCHOUER le chargement.

Avant : `load()` affichait l'erreur et rendait la main, `get_model()` mettait en cache le modèle aux poids
aléatoires : le service démarrait et classait au hasard. Nécessite torch (sinon les tests sont ignorés).
"""
import pytest

torch = pytest.importorskip("torch")

from contextguard.model.model_guard import ContextGuardModel, ModelLoadError  # noqa: E402
from contextguard.test._app_helpers import make_client, signup, analyse  # noqa: E402

PARAMS = dict(vocab_size=100, d_model=16, max_seq_len=16, num_heads=2, feed_forward_factor=2,
              dropout=0.0, num_layer=1, num_classe=4)


def test_load_chemin_inexistant_leve(tmp_path):
    m = ContextGuardModel(**PARAMS)
    with pytest.raises(ModelLoadError, match="introuvable"):
        m.load(str(tmp_path / "absent.pt"))
    assert m.is_loaded is False


def test_load_fichier_corrompu_leve(tmp_path):
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"ceci n'est pas un modele")
    m = ContextGuardModel(**PARAMS)
    with pytest.raises(ModelLoadError, match="Impossible de charger"):
        m.load(str(bad))
    assert m.is_loaded is False


def test_save_puis_load_redonne_les_memes_sorties(tmp_path):
    torch.manual_seed(0)
    a = ContextGuardModel(**PARAMS).eval()
    path = str(tmp_path / "m.pt")
    a.save(path)
    torch.manual_seed(123)  # b démarre avec d'autres poids : load() doit les remplacer
    b = ContextGuardModel(**PARAMS)
    b.load(path)
    b.eval()
    assert b.is_loaded is True
    ids = torch.randint(0, 100, (2, 16))
    mask = torch.ones(2, 16, dtype=torch.long)
    with torch.inference_mode():
        assert torch.allclose(a(ids, mask), b(ids, mask), atol=1e-6)


def test_save_ne_masque_plus_les_erreurs(tmp_path):
    m = ContextGuardModel(**PARAMS)
    with pytest.raises(RuntimeError, match="Erreur de sauvegarde"):
        m.save(str(tmp_path / "dossier_inexistant" / "m.pt"))


def test_get_model_ne_met_rien_en_cache_si_le_modele_manque(tmp_path, monkeypatch):
    make_client(tmp_path, monkeypatch)
    from contextguard.api import state
    monkeypatch.setattr(state, "MODEL_PATH", str(tmp_path / "absent.pt"))
    for _ in range(2):  # la 2e tentative doit échouer aussi : l'échec n'a pas été mis en cache
        with pytest.raises(ModelLoadError):
            state.get_model()
        assert state._MODEL is None


def test_analyse_repond_503_si_le_modele_est_indisponible(tmp_path, monkeypatch):
    client, r = make_client(tmp_path, monkeypatch)
    monkeypatch.setattr(r, "get_model", lambda: (_ for _ in ()).throw(ModelLoadError("introuvable")))
    user, pwd, token = signup(client)
    resp = analyse(client, user, pwd, token, "bonjour tout le monde")
    assert resp.status_code == 503
    assert resp.json()["detail"] == "MODEL_UNAVAILABLE"


def test_load_refuse_un_pickle_piege_sans_l_executer(tmp_path):
    """Un .pt dont le pickle exécute du code ne doit RIEN exécuter (weights_only=True)."""
    import io
    import os
    import zstandard as zstd

    marker = tmp_path / "code_execute"

    class Piege:
        def __reduce__(self):
            return (os.mkdir, (str(marker),))  # effet visible si le pickle est exécuté

    buf = io.BytesIO()
    torch.save({"model_state_dict": Piege(), "params": PARAMS}, buf)
    path = tmp_path / "piege.pt"
    path.write_bytes(zstd.compress(buf.getvalue(), level=3))

    m = ContextGuardModel(**PARAMS)
    with pytest.raises(ModelLoadError):
        m.load(str(path))
    assert not marker.exists(), "le pickle piégé a été exécuté !"


def _threads(code, **env):
    import os
    import subprocess
    import sys
    e = {k: v for k, v in os.environ.items() if k != "CONTEXTGUARD_TORCH_THREADS"}
    e["OBSIDIAN_LOG_CONSOLE"] = "CRITICAL"
    e.update(env)
    r = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_importer_model_guard_ne_change_pas_les_threads_de_torch():
    out = _threads("import torch; a = torch.get_num_threads(); import contextguard.model.model_guard; "
                   "print(a == torch.get_num_threads())")
    assert out == "True"


def test_configure_torch_threads_opt_in():
    out = _threads("import torch; from contextguard.model.model_guard import configure_torch_threads as c; "
                   "print(c(), torch.get_num_threads())", CONTEXTGUARD_TORCH_THREADS="1")
    assert out == "1 1"


def test_configure_torch_threads_valeur_invalide_ignoree():
    out = _threads("from contextguard.model.model_guard import configure_torch_threads as c; print(c())",
                   CONTEXTGUARD_TORCH_THREADS="beaucoup")
    assert out == "None"
