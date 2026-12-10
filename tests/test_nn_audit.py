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
