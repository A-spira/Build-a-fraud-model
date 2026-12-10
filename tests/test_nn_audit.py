"""Audit de l'extension NN (E5, E7, bootstrap D) : garde-fous et cohérence.

Les tests qui lisent des résultats d'audit sont ignorés tant que ceux-ci
n'existent pas (``make nn-audit``)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import nn_audit as NA
import nn_experiments as NX

R = NX.RESULTS_DIR


def needs(name):
    return pytest.mark.skipif(not (R / name).exists(), reason=f"{name} absent (make nn-audit)")


def test_ensemble_seeds_never_share_a_network():
    """Un ensemble de seed s utilise s..s+4 : seeds espacées d'au moins 5."""
    seeds = sorted(NA.E5_SEEDS + NA.E7_EXTRA_SEEDS)
    assert len(set(seeds)) == len(seeds)
    assert min(np.diff(seeds)) >= 5


def test_e5_arms_definition():
    arms = NA.e5_arms()
    v2 = NX.retained_mlp_params()
    assert set(arms) == {"v2", "v2+chauffe10", "v2+pos_weight1",
                         "v2+chauffe10+pos_weight1", "reco_journal"}
    for name, arm in arms.items():
        assert arm["params"]["refit_full"] is True and arm["params"]["n_seeds"] == 5
    assert arms["v2"]["params"]["pos_weight"] == v2["pos_weight"]
    assert arms["v2+pos_weight1"]["params"]["pos_weight"] == 1.0
    assert arms["v2+chauffe10"]["min_epochs"] == 10 and arms["v2"]["min_epochs"] == 0


def test_bootstrap_comparison_degenerate_cases():
    """Deux bras identiques : écart nul et IC réduits à 0."""
    rng = np.random.default_rng(0)
    n, seeds = 300, [0, 1, 2]
    y = (rng.random(n) < 0.1).astype(int)
    rows = []
    for v in ("a", "b"):
        for s in seeds:
            rows.append(pd.DataFrame({"variant": v, "run_seed": s, "PolicyNumber": np.arange(n),
                                      "y": y, "proba": y * 0.5 + rng.random(n) * 0 + 0.1 * s}))
    out = NA.bootstrap_comparison(pd.concat(rows), "a", "b", 30, 0)
    assert out["delta"] == 0.0
    assert out["ci_seeds_claims_low"] <= 0.0 <= out["ci_seeds_claims_high"]
    assert not out["solid_gain"]


@needs("E5_runs.csv")
def test_e5_seed42_reproduces_published_v2_folds():
    """Ancrage : le bras v2 à la seed 42 rejoue exactement le MLP v2 publié."""
    runs = pd.read_csv(R / "E5_runs.csv").query("arm == 'v2' and seed == 42").sort_values("fold")
    v2 = (pd.read_csv(NA.V2_RESULTS / "cv_folds.csv")
          .query("model == @NA.MLP_KEY").sort_values("fold"))
    np.testing.assert_allclose(runs["pr_auc"].to_numpy(), v2["pr_auc"].to_numpy(),
                               rtol=0, atol=1e-12)


@needs("E5_runs.csv")
def test_e5_never_sees_1996():
    preds = pd.read_csv(R / "E5_predictions.csv.gz")
    frame = NX.F.load_model_frame()
    years = frame.set_index("PolicyNumber").loc[preds["PolicyNumber"].unique(), "Year"]
    assert int(years.max()) <= 1995


@needs("E7_selection.csv")
def test_e7_selection_replays_v2_rule_for_seed42():
    """Avec l'ensemble de la seed 42 (= v2 publié), la règle redonne la sélection v2."""
    import json
    sel = pd.read_csv(R / "E7_selection.csv").set_index("seed")
    v2 = json.loads((NA.V2_RESULTS / "cv_selection.json").read_text())
    assert sel.loc[42, "best_cv"] == v2["best_cv"]
    assert sel.loc[42, "retained_family"] == v2["retained_family"]
    assert len(sel) >= 10


# --------------------------------------------------------------------------- #
# Second audit: E6 rise at equal epoch, E5 claims bootstrap
# --------------------------------------------------------------------------- #
def _synthetic_history():
    """Two arms x two seeds with a known answer at H = 3.

    a/0: losses 4, 2, 3, 1  -> at H=3: 3 / min(4, 2, 3) = 1.5
    a/1: losses 5, 1, 4     -> at H=3: 4 / 1           = 4.0   (median a = 2.75)
    b/0: losses 2, 2, 2, 2  -> 1.0
    b/1: losses 3, 1, 2     -> 2.0                             (median b = 1.5)
    The shortest training has 3 epochs, so H_min = 3."""
    rows = []
    for arm, seed, losses in [("a", 0, [4, 2, 3, 1]), ("a", 1, [5, 1, 4]),
                              ("b", 0, [2, 2, 2, 2]), ("b", 1, [3, 1, 2])]:
        rows += [{"arm": arm, "seed": seed, "epoch": e, "val_loss": float(v)}
                 for e, v in enumerate(losses, start=1)]
    return pd.DataFrame(rows)


def test_equal_epoch_rise_known_answer():
    hist = _synthetic_history()
    r = NA.equal_epoch_rise(hist, 3)
    assert r.loc[("a", 0)] == 1.5 and r.loc[("a", 1)] == 4.0
    assert r.loc[("b", 0)] == 1.0 and r.loc[("b", 1)] == 2.0
    summary = pd.DataFrame({"arm": ["a", "b"], "test_pr_auc_mean": [0.1, 0.2]})
    out = NA.add_equal_epoch_columns(summary, hist).set_index("arm")
    assert (out["h_min"] == 3).all()
    assert out.loc["a", "val_loss_rise_at_hmin_median"] == 2.75
    assert out.loc["b", "val_loss_rise_at_hmin_median"] == 1.5
    assert out.loc["a", "n_epochs_median"] == 3.5
    assert "val_loss_rise_at_h10_median" not in out        # H = 10 > shortest training
    # Existing columns are untouched, and a second pass gives the same frame.
    assert list(out["test_pr_auc_mean"]) == [0.1, 0.2]
    again = NA.add_equal_epoch_columns(out.reset_index(), hist)
    pd.testing.assert_frame_equal(again, out.reset_index())


def test_equal_epoch_rise_rejects_too_short_training():
    with pytest.raises(ValueError):
        NA.equal_epoch_rise(_synthetic_history(), 4)


def test_fast_ap_matches_sklearn():
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = (rng.random(400) < 0.07).astype(int)
        y[0] = 1
        s = np.round(rng.random(400) + 0.3 * y, 2)        # rounding creates ties
        assert abs(NA.fast_ap(y, s) - average_precision_score(y, s)) < 1e-12


def test_bootstrap_e5_degenerate_identical_arms():
    """Two identical arms (and identical ensembles): zero gap, CIs reduced to 0."""
    rng = np.random.default_rng(0)
    rows = []
    for fold in (1, 2):
        y = (rng.random(200) < 0.1).astype(int)
        y[0] = 1
        p = rng.random(200) + 0.2 * y
        for arm in ("v2", "other"):
            for seed in (42, 100, 200):
                rows.append(pd.DataFrame({"arm": arm, "seed": seed, "fold": fold,
                                          "PolicyNumber": np.arange(200) + 1000 * fold,
                                          "y": y, "proba": p}))
    out = NA.bootstrap_e5(pd.concat(rows, ignore_index=True), 40, 0).iloc[0]
    assert out["arm_a"] == "other" and out["arm_b"] == "v2"
    assert out["delta"] == 0.0
    for c in ("ci_seeds_low", "ci_seeds_high", "ci_seeds_claims_low", "ci_seeds_claims_high"):
        assert out[c] == 0.0
    assert not out["solid_gain"]


@needs("bootstrap_E5.csv")
def test_bootstrap_e5_point_estimates_match_e5_summary():
    """The bootstrap point estimate is the E5 gap with v2 (same statistic)."""
    b = pd.read_csv(R / "bootstrap_E5.csv").set_index("arm_a")
    s = pd.read_csv(R / "E5_summary.csv").set_index("arm")
    assert set(b.index) == set(s.index) - {"v2"}
    for arm, row in b.iterrows():
        assert abs(row["delta"] - s.loc[arm, "delta_vs_v2"]) < 1e-12
        assert row["ci_seeds_claims_low"] <= row["delta"] <= row["ci_seeds_claims_high"]
        assert row["n_boot"] == NA.BOOT_B


@needs("E6_history.csv")
def test_e6_equal_epoch_columns_recomputable_from_history():
    s = pd.read_csv(R / "E6_summary.csv")
    hist = pd.read_csv(R / "E6_history.csv")
    pd.testing.assert_frame_equal(NA.add_equal_epoch_columns(s, hist), s)
    assert int(s["h_min"].iloc[0]) == int(hist.groupby(["arm", "seed"])["epoch"].max().min())
