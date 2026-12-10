"""The "Neural Networks" extension (block 5).

1996 safeguard, scikit-learn contract of the plain MLP, shape of ``history_``,
determinism (two identical runs), effect of ``min_epochs``, and neutrality of
the new ``EmbeddingMLPClassifier`` parameters at their defaults (the v2 results
must stay byte-identical).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import features as F
import models as M
import nn_experiments as NX

# Light hyperparameters: the tests stay fast.
LIGHT = dict(hidden_layers=[8], max_epochs=4, n_seeds=2, batch_size=256,
             validation_fraction=0.2)
N_SUB = 2000


@pytest.fixture(scope="module")
def pseudo(frame, cfg_v2):
    """Small subset of the pseudo split (1994 -> 1995), PolicyNumber order kept."""
    train, test = F.temporal_split(frame, cfg_v2, pseudo=True)
    Xtr, ytr = F.split_xy(train)
    Xte, yte = F.split_xy(test)
    return Xtr.iloc[:N_SUB], ytr.iloc[:N_SUB], Xte.iloc[:800], yte.iloc[:800]


# --------------------------------------------------------------------------- #
# 1996 safeguard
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
    NX.assert_no_1996(clean, cfg_v2, "test")       # does not raise


# --------------------------------------------------------------------------- #
# scikit-learn contract and history_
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
# Determinism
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
# min_epochs (E3b fix)
# --------------------------------------------------------------------------- #
def test_plain_mlp_min_epochs_warmup_defers_selection(pseudo, cfg_v2):
    """With min_epochs >= max_epochs, no epoch is selected: the final weights are
    kept (best_epoch == max_epochs)."""
    Xtr, ytr, Xte, yte = pseudo
    params = {**LIGHT, "early_stopping": True, "min_epochs": LIGHT["max_epochs"]}
    pipe = NX.plain_pipeline(Xtr.columns, cfg_v2, params, seed=0, record_history=True)
    pipe.fit(Xtr, ytr)
    assert all(e == LIGHT["max_epochs"] for e in pipe.named_steps["clf"].best_epochs_)


# --------------------------------------------------------------------------- #
# Neutrality of the new EmbeddingMLPClassifier parameters (v2 guarantee)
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


# --------------------------------------------------------------------------- #
# Audit: the summary CSVs reflect the parameters actually used (H)
# --------------------------------------------------------------------------- #
def test_arm_option_reads_params_then_spec():
    """Finding H: ``onehot_min10`` passes min_epochs in ``params`` (plain MLP),
    ``embeddings_min10`` at the arm level; the summary must read both."""
    arms = {a["variant"]: a for a in NX.experiment_arms("E3", pd.Series([0] * 90 + [1] * 10))}
    assert NX.arm_option(arms["onehot_min10"], "min_epochs", 0) == 10
    assert NX.arm_option(arms["embeddings_min10"], "min_epochs", 0) == 10
    assert NX.arm_option(arms["one-hot"], "min_epochs", 0) == 0
    assert NX.arm_option(arms["embeddings_valloss"], "early_stopping_metric", "pr_auc") == "loss"


@pytest.mark.parametrize("exp", NX.ALL_EXPERIMENTS)
def test_committed_summary_reflects_params_used(exp, cfg_v2):
    """Each row of ``<E>_summary.csv`` describes the settings actually passed to
    the estimators by ``experiment_arms``."""
    _, ytr, _, _ = NX.load_pseudo_split(cfg_v2)
    s = pd.read_csv(NX.RESULTS_DIR / f"{exp}_summary.csv").set_index("variant")
    for spec in NX.experiment_arms(exp, ytr):
        row, p = s.loc[spec["variant"]], spec["params"]
        assert int(row["min_epochs"]) == NX.arm_option(spec, "min_epochs", 0), spec["variant"]
        assert row["es_metric"] == NX.arm_option(spec, "early_stopping_metric", "pr_auc")
        assert np.isclose(row["pos_weight"], p.get("pos_weight", 1.0))
        assert np.isclose(row["dropout"], p.get("dropout", 0.0))
        assert np.isclose(row["weight_decay"], p.get("weight_decay", 0.0))
        assert int(row["n_seeds"]) == p.get("n_seeds", 1)
        assert row["hidden_layers"] == str(p.get("hidden_layers"))


@pytest.mark.parametrize("exp", NX.ALL_EXPERIMENTS)
def test_runs_and_predictions_match_summary(exp):
    """Per-seed traceability: the mean of the runs gives back the summary, and the
    PR-AUC recomputed from the saved probabilities gives back that of each run."""
    from sklearn.metrics import average_precision_score
    s = pd.read_csv(NX.RESULTS_DIR / f"{exp}_summary.csv").set_index("variant")
    runs = pd.read_csv(NX.RESULTS_DIR / f"{exp}_runs.csv")
    means = runs.groupby("variant")["test_pr_auc"].mean()
    np.testing.assert_allclose(means.loc[s.index], s["test_pr_auc_mean"], rtol=0, atol=1e-12)
    preds = pd.read_csv(NX.RESULTS_DIR / f"{exp}_predictions.csv.gz")
    assert (preds.groupby(["variant", "run_seed"]).size().nunique() == 1)   # same 1995 everywhere
    for (variant, seed), g in preds.groupby(["variant", "run_seed"]):
        ap = average_precision_score(g["y"], g["proba"])
        ref = runs.query("variant == @variant and run_seed == @seed")["test_pr_auc"].iloc[0]
        assert np.isclose(ap, ref, rtol=0, atol=1e-12)


def test_timings_are_kept_out_of_result_csvs():
    """Durations only go into timings.csv (excluded from the determinism checks)."""
    for path in NX.RESULTS_DIR.glob("*.csv"):
        if path.name != "timings.csv":
            assert "fit_seconds" not in pd.read_csv(path, nrows=1).columns, path.name
