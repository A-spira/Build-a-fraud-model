"""Extension « Neural Networks » (bloc 5).

Garde-fou 1996, contrat scikit-learn du MLP nu, forme de ``history_``,
déterminisme (deux runs identiques), effet de ``min_epochs``, et neutralité des
nouveaux paramètres de ``EmbeddingMLPClassifier`` à leurs défauts (les résultats
v2 doivent rester identiques à l'octet près).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import features as F
import models as M
import nn_experiments as NX

# Hyperparamètres légers : les tests restent rapides.
LIGHT = dict(hidden_layers=[8], max_epochs=4, n_seeds=2, batch_size=256,
             validation_fraction=0.2)
N_SUB = 2000


@pytest.fixture(scope="module")
def pseudo(frame, cfg_v2):
    """Petit sous-ensemble du split pseudo (1994 -> 1995), ordre temporel gardé."""
    train, test = F.temporal_split(frame, cfg_v2, pseudo=True)
    Xtr, ytr = F.split_xy(train)
    Xte, yte = F.split_xy(test)
    return Xtr.iloc[:N_SUB], ytr.iloc[:N_SUB], Xte.iloc[:800], yte.iloc[:800]


# --------------------------------------------------------------------------- #
# Garde-fou 1996
# --------------------------------------------------------------------------- #
def test_pseudo_split_never_contains_1996(cfg_v2):
    Xtr, ytr, Xte, yte = NX.load_pseudo_split(cfg_v2)
    for X in (Xtr, Xte):
        assert (X["Year"] == 1996).sum() == 0
        assert int(X["Year"].max()) <= 1995


def test_cv_frame_never_contains_1996(cfg_v2):
    X, y = NX.load_cv_frame(cfg_v2)
    assert (X["Year"] == 1996).sum() == 0
    assert int(X["Year"].max()) <= 1995


def test_assert_no_1996_raises_on_leak(cfg_v2):
    leaked = pd.DataFrame({"Year": [1994, 1995, 1996]})
    with pytest.raises(AssertionError):
        NX.assert_no_1996(leaked, cfg_v2, "test")
    clean = pd.DataFrame({"Year": [1994, 1995]})
    NX.assert_no_1996(clean, cfg_v2, "test")       # ne lève pas


# --------------------------------------------------------------------------- #
# Contrat scikit-learn et history_
# --------------------------------------------------------------------------- #
def test_plain_mlp_sklearn_contract_and_history(pseudo, cfg_v2):
    Xtr, ytr, Xte, yte = pseudo
    pipe = NX.plain_pipeline(Xtr.columns, cfg_v2, {**LIGHT, "early_stopping": True},
                             seed=0, record_history=True)
    pipe.fit(Xtr, ytr)
    proba = pipe.predict_proba(Xte)
    assert proba.shape == (len(Xte), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert set(np.unique(pipe.predict(Xte))).issubset({0, 1})
    clf = pipe.named_steps["clf"]
    assert list(clf.classes_) == [0, 1]
    assert len(clf.nets_) == LIGHT["n_seeds"]
    hist = pd.DataFrame(clf.history_, columns=NX.HISTORY_COLS)
    assert list(hist.columns) == NX.HISTORY_COLS
    assert hist["seed"].nunique() == LIGHT["n_seeds"]
    assert hist["epoch"].between(1, LIGHT["max_epochs"]).all()
    assert hist["val_pr_auc"].between(0, 1).all()
    assert hist["val_roc_auc"].between(0, 1).all()
    assert (hist["grad_norm_mean"] >= 0).all()
    assert np.isfinite(hist[["train_loss", "val_loss"]].to_numpy()).all()


def test_plain_mlp_no_history_when_flag_off(pseudo, cfg_v2):
    Xtr, ytr, Xte, yte = pseudo
    pipe = NX.plain_pipeline(Xtr.columns, cfg_v2, {**LIGHT, "early_stopping": True},
                             seed=0, record_history=False)
    pipe.fit(Xtr, ytr)
    assert pipe.named_steps["clf"].history_ == []


# --------------------------------------------------------------------------- #
# Déterminisme
# --------------------------------------------------------------------------- #
def test_plain_mlp_two_runs_identical(pseudo, cfg_v2):
    Xtr, ytr, Xte, yte = pseudo

    def run():
        pipe = NX.plain_pipeline(Xtr.columns, cfg_v2, {**LIGHT, "early_stopping": True},
                                 seed=0, record_history=True)
        pipe.fit(Xtr, ytr)
        return (M.raw_scores(pipe, Xte),
                pd.DataFrame(pipe.named_steps["clf"].history_, columns=NX.HISTORY_COLS))

    s1, h1 = run()
    s2, h2 = run()
    np.testing.assert_array_equal(s1, s2)
    pd.testing.assert_frame_equal(h1, h2)


# --------------------------------------------------------------------------- #
# min_epochs (correctif E3b)
# --------------------------------------------------------------------------- #
def test_plain_mlp_min_epochs_warmup_defers_selection(pseudo, cfg_v2):
    """Avec min_epochs >= max_epochs, aucune époque n'est sélectionnée : on garde
    les poids finaux (best_epoch == max_epochs)."""
    Xtr, ytr, Xte, yte = pseudo
    params = {**LIGHT, "early_stopping": True, "min_epochs": LIGHT["max_epochs"]}
    pipe = NX.plain_pipeline(Xtr.columns, cfg_v2, params, seed=0, record_history=True)
    pipe.fit(Xtr, ytr)
    assert all(e == LIGHT["max_epochs"] for e in pipe.named_steps["clf"].best_epochs_)


# --------------------------------------------------------------------------- #
# Neutralité des nouveaux paramètres d'EmbeddingMLPClassifier (garantie v2)
# --------------------------------------------------------------------------- #
def test_embedding_new_params_default_is_byte_identical(pseudo, cfg_v2):
    Xtr, ytr, Xte, yte = pseudo

    def scores(**extra):
        pipe = M.build_pipeline("mlp", Xtr.columns, cfg_v2, NX.FEATURE_SET)
        pipe.set_params(clf__hidden_layers=[8], clf__max_epochs=4, clf__patience=2,
                        clf__n_seeds=2, clf__validation_fraction=0.2, **extra)
        pipe.fit(Xtr, ytr)
        return M.raw_scores(pipe, Xte)

    base = scores()
    explicit = scores(clf__min_epochs=0, clf__early_stopping_metric="pr_auc")
    np.testing.assert_array_equal(base, explicit)
