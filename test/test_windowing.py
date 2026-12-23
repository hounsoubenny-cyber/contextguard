"""Découpage en fenêtres : couverture complète, queue toujours vue, coût borné. Pur Python."""
import pytest

from contextguard.model.windowing import window_starts, split_windows, pick_worst_window


def test_texte_court_une_seule_fenetre():
    assert window_starts(5, 10, 5) == [0]
    assert window_starts(10, 10, 5) == [0]
    wins, truncated = split_windows(list(range(7)), 10)
    assert wins == [list(range(7))] and truncated is False


def test_la_derniere_fenetre_est_alignee_sur_la_fin():
    for n in (11, 25, 100, 1001):
        starts = window_starts(n, 10, 5)
        assert starts[-1] == n - 10
        assert starts == sorted(set(starts)), "départs distincts et croissants"


@pytest.mark.parametrize("window, stride", [(10, 5), (254, 127), (7, 3)])
def test_toute_suite_de_stride_plus_un_tokens_est_entierement_dans_une_fenetre(window, stride):
    for n in range(window + 1, window * 6):
        starts = window_starts(n, window, stride)
        span = stride + 1
        for s in range(0, n - span + 1):
            assert any(w <= s and s + span <= w + window for w in starts), (n, s)


def test_tout_token_est_couvert():
    ids = list(range(500))
    wins, truncated = split_windows(ids, 30, 15, max_windows=1000)
    assert truncated is False
    assert set(t for w in wins for t in w) == set(ids)


def test_plafond_de_fenetres_garde_le_debut_et_la_fin_et_le_signale():
    ids = list(range(10_000))
    wins, truncated = split_windows(ids, 30, 15, max_windows=8)
    assert truncated is True and len(wins) == 8
    assert wins[0][0] == 0
    assert wins[-1][-1] == 9_999, "la queue du texte est toujours analysée"


def test_parametres_invalides():
    with pytest.raises(ValueError):
        window_starts(10, 0, 1)
    with pytest.raises(ValueError):
        split_windows([1, 2, 3], 2, max_windows=1)


def test_pick_worst_window():
    probs = [[0.9, 0.1, 0, 0], [0.2, 0.7, 0.1, 0], [0.5, 0.5, 0, 0]]
    assert pick_worst_window(probs, safe_index=0) == 1
