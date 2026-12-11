"""The key figures of the diary, the README, the oral notes and the errata match
the CSVs produced by the code (no hand-copied number can drift).

Each value is recomputed from ``reports/nn/results`` or ``reports/bloc4/results``,
formatted the English way (decimal point, Unicode minus ``−``), then searched
for in the text. Before the translation (git tag ``fr-original``) the same
checks used the French format.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

import nn_experiments as NX

ROOT = NX.PROJECT_ROOT
R = NX.RESULTS_DIR
DIARY = (ROOT / "reports" / "nn" / "diary.md").read_text(encoding="utf-8")
APPENDIX = (ROOT / "reports" / "nn" / "diary_appendix.md").read_text(encoding="utf-8")
ORAL = (ROOT / "reports" / "nn" / "oral_notes.md").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")
ERRATA = (ROOT / "reports" / "errata.md").read_text(encoding="utf-8")
NOTEBOOK = "\n".join("".join(c["source"]) for c in json.loads(
    (ROOT / "notebooks" / "05_neural_network.ipynb").read_text(encoding="utf-8"))["cells"])


def en(x: float, d: int, sign: bool = False) -> str:
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "−")


def ci(lo: float, hi: float, d: int) -> str:
    return f"[{en(lo, d, True)}, {en(hi, d, True)}]"


@pytest.fixture(scope="module")
def e5():
    return pd.read_csv(R / "E5_summary.csv").set_index("arm")


@pytest.fixture(scope="module")
def e7():
    return pd.read_csv(R / "E7_selection.csv")


@pytest.fixture(scope="module")
def boot():
    return pd.read_csv(R / "bootstrap_D.csv").set_index(["experiment", "arm_a"])


@pytest.fixture(scope="module")
def boot5():
    return pd.read_csv(R / "bootstrap_E5.csv").set_index("arm_a")


@pytest.fixture(scope="module")
def e6():
    return pd.read_csv(R / "E6_summary.csv").set_index("arm")


def test_e5_figures(e5):
    v2, pw1, reco = e5.loc["v2"], e5.loc["v2+pos_weight1"], e5.loc["reco_journal"]
    assert f"{en(v2.cv_pr_auc_mean, 4)} ± {en(v2.cv_pr_auc_std, 4)}" in DIARY
    assert en(reco.cv_pr_auc_mean, 4) in DIARY and en(reco.cv_pr_auc_mean, 4) in ORAL
    assert en(pw1.delta_vs_v2, 3) in README and en(pw1.delta_vs_v2, 3) in ORAL
    assert en(abs(pw1.n_se), 1) + " SE" in DIARY and en(abs(pw1.n_se), 1) + " SE" in ORAL
    assert (e5.drop("v2")["verdict"] != "dépasse v2 (> 2 ES)").all()     # "we keep v2"
    assert "we keep v2" in DIARY.lower()


def test_e5_claims_bootstrap_figures(boot5):
    """Point 3: wherever "7.5 SE" appears, the seeds + claims CI appears too."""
    pw1 = boot5.loc["v2+pos_weight1"]
    assert ci(pw1.ci_seeds_claims_low, pw1.ci_seeds_claims_high, 4) in DIARY
    for text in (README, ORAL):
        assert ci(pw1.ci_seeds_claims_low, pw1.ci_seeds_claims_high, 3) in text
    assert bool(pw1.solid_gain)                        # robust, within this protocol
    assert not bool(boot5.loc["v2+chauffe10", "solid_gain"])
    for text in (DIARY, README, ORAL):
        assert "same folds" in text                    # the tuning bias is recalled
        assert "proven effect" not in text.lower()


def test_e6_equal_epoch_figures(e6):
    """Point 2: equal-epoch rise of v2 and pos_weight=1; the retracted sentence is gone."""
    r = e6["val_loss_rise_at_hmin_median"]
    for text in (DIARY, ORAL):
        assert f"×{r['v2']:.1f}" in text and f"×{r['pos_weight=1']:.1f}" in text
    for text in (DIARY, APPENDIX, ORAL, README, ERRATA, NOTEBOOK):
        assert "comme nous l'écrivions" not in text
        assert "not, as we wrote" not in text


def test_e7_figures(e7):
    m = e7["mlp_cv_pr_auc"]
    assert f"{en(m.mean(), 4)} ± {en(m.std(ddof=1), 4)}" in DIARY
    assert f"{en(m.mean(), 3)} ± {en(m.std(ddof=1), 3)}" in ORAL
    assert f"{en(m.mean(), 3)} ± {en(m.std(ddof=1), 3)}" in README
    n_first = int((e7["best_cv"] == "mlp").sum())
    assert f"{n_first} times out of {len(e7)}" in DIARY + ORAL
    counts = e7["retained_family"].value_counts()
    assert f"LR {counts['logreg']}, EBM {counts['ebm']}, RF {counts['rf']}" in DIARY
    assert f"LR {counts['logreg']} times, EBM {counts['ebm']} times" in ORAL
    rf = f"{counts['rf']} time" + ("s" if counts["rf"] > 1 else "")
    assert (f"logistic regression {counts['logreg']} times, EBM {counts['ebm']} times, "
            f"**RF {rf}**") in ERRATA


def test_bootstrap_figures(boot):
    e3 = boot.loc[("E3", "embeddings_min10")]
    assert ci(e3.ci_seeds_claims_low, e3.ci_seeds_claims_high, 4) in DIARY
    assert ci(e3.ci_seeds_claims_low, e3.ci_seeds_claims_high, 3) in ORAL
    assert not bool(e3.solid_gain)
    assert "only solid gain" not in README and "only solid gain" not in ORAL


def test_business_reading_figures():
    dec = pd.read_csv(ROOT / "reports" / "bloc4" / "results" / "threshold_decisions.csv").set_index("model")
    mc = pd.read_csv(ROOT / "reports" / "bloc4" / "results" / "threshold_mcnemar.csv")
    tp = dec["tp"].astype(int)
    total = int(dec["tp"].iloc[0] + dec["fn"].iloc[0])
    text = (f"it finds {tp['business']} frauds, versus {tp['mlp__fs_basepolicy']} for the "
            f"network and\n{tp['rf__fs_basepolicy']} for the RF (out of {total})")
    assert text in ORAL
    p = mc.set_index(["model_a", "model_b"]).loc[("business", "mlp__fs_basepolicy"), "mcnemar_p"]
    assert f"p = {p:.2f}" in ORAL and f"p = {p:.2f}" in DIARY
