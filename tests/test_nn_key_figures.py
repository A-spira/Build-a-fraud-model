"""Les chiffres clés du journal, du README et de la fiche d'oral correspondent
aux CSV produits par le code (aucun chiffre recopié à la main ne peut dériver).

Chaque valeur est recalculée depuis ``reports/nn/results`` ou
``reports/bloc4/results``, formatée à la française, puis cherchée dans le texte.
"""
from __future__ import annotations

import pandas as pd
import pytest

import nn_experiments as NX

ROOT = NX.PROJECT_ROOT
R = NX.RESULTS_DIR
DIARY = (ROOT / "reports" / "nn" / "diary.md").read_text(encoding="utf-8")
ORAL = (ROOT / "reports" / "nn" / "oral_notes.md").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")
ERRATA = (ROOT / "reports" / "errata.md").read_text(encoding="utf-8")


def fr(x: float, d: int, sign: bool = False) -> str:
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


@pytest.fixture(scope="module")
def e5():
    return pd.read_csv(R / "E5_summary.csv").set_index("arm")


@pytest.fixture(scope="module")
def e7():
    return pd.read_csv(R / "E7_selection.csv")


@pytest.fixture(scope="module")
def boot():
    return pd.read_csv(R / "bootstrap_D.csv").set_index(["experiment", "arm_a"])


def test_e5_figures(e5):
    v2, pw1, reco = e5.loc["v2"], e5.loc["v2+pos_weight1"], e5.loc["reco_journal"]
    assert f"{fr(v2.cv_pr_auc_mean, 4)} ± {fr(v2.cv_pr_auc_std, 4)}" in DIARY
    assert fr(reco.cv_pr_auc_mean, 4) in DIARY and fr(reco.cv_pr_auc_mean, 4) in ORAL
    assert fr(pw1.delta_vs_v2, 3) in README and fr(pw1.delta_vs_v2, 3) in ORAL
    assert fr(abs(pw1.n_se), 1) + " ES" in DIARY and fr(abs(pw1.n_se), 1) + " ES" in ORAL
    assert (e5.drop("v2")["verdict"] != "dépasse v2 (> 2 ES)").all()     # « on garde v2 »
    assert "On garde v2" in DIARY or "on garde v2" in DIARY


def test_e7_figures(e7):
    m = e7["mlp_cv_pr_auc"]
    assert f"{fr(m.mean(), 4)} ± {fr(m.std(ddof=1), 4)}" in DIARY
    assert f"{fr(m.mean(), 3)} ± {fr(m.std(ddof=1), 3)}" in ORAL
    assert f"{fr(m.mean(), 3)} ± {fr(m.std(ddof=1), 3)}" in README
    n_first = int((e7["best_cv"] == "mlp").sum())
    assert f"{n_first} fois sur {len(e7)}" in DIARY + ORAL
    counts = e7["retained_family"].value_counts()
    assert f"LR {counts['logreg']}, EBM {counts['ebm']}, RF {counts['rf']}" in DIARY
    assert f"LR {counts['logreg']} fois, EBM {counts['ebm']} fois" in ORAL
    assert f"régression logistique {counts['logreg']} fois, EBM {counts['ebm']} fois, **RF {counts['rf']} fois**" in ERRATA


def test_bootstrap_figures(boot):
    e3 = boot.loc[("E3", "embeddings_min10")]
    assert f"[{fr(e3.ci_seeds_claims_low, 4, True)} ; {fr(e3.ci_seeds_claims_high, 4, True)}]" in DIARY
    assert f"[{fr(e3.ci_seeds_claims_low, 3, True)} ; {fr(e3.ci_seeds_claims_high, 3, True)}]" in ORAL
    assert not bool(e3.solid_gain)
    assert "seul gain solide" not in README and "seul gain solide" not in ORAL.replace("« seul gain solide »", "")


def test_business_reading_figures():
    dec = pd.read_csv(ROOT / "reports" / "bloc4" / "results" / "threshold_decisions.csv").set_index("model")
    mc = pd.read_csv(ROOT / "reports" / "bloc4" / "results" / "threshold_mcnemar.csv")
    tp = dec["tp"].astype(int)
    total = int(dec["tp"].iloc[0] + dec["fn"].iloc[0])
    text = (f"elle trouve {tp['business']} fraudes, contre {tp['mlp__fs_basepolicy']} pour le "
            f"réseau et\n{tp['rf__fs_basepolicy']} pour la RF (sur {total})")
    assert text in ORAL
    p = mc.set_index(["model_a", "model_b"]).loc[("business", "mlp__fs_basepolicy"), "mcnemar_p"]
    assert f"p = {fr(p, 2)}" in ORAL and f"p = {fr(p, 2)}" in DIARY
