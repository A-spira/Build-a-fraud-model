"""Extension « Neural Networks » — expériences d'audit (E5, E7, bootstrap D).

Protocole pré-enregistré dans ``reports/nn/preregistration.md`` (commité AVANT
tout calcul). Ce module ne modifie ni la sélection v2 ni le bloc 4 :

- **E5** : configuration finale. Cinq bras en CV ancrée <= 1995 (v2, v2 + chauffe,
  v2 + ``pos_weight=1``, v2 + les deux, config recommandée par le journal), 5
  ensembles de 5 réseaux par bras, ``refit_full=True`` partout.
- **E7** : robustesse de « MLP 1er en CV ». E7a : distribution de 10 ensembles
  MLP v2 en CV. E7b : sensibilité de la règle 1-SE (``evaluate.select_on_cv``)
  quand on remplace les scores par fold du MLP par ceux de chaque ensemble.
- **Bootstrap D** : IC des écarts E1 et E3 quand on rééchantillonne les seeds
  seules, puis les seeds ET les sinistres de 1995.

Garde-fous : 1996 n'est jamais chargé (``assert_no_1996`` via
``nn_experiments.load_cv_frame`` / ``load_pseudo_split``) ; les fichiers de
``reports/v2/`` sont lus, jamais écrits ; aucune durée dans les CSV de
résultats (``timings.csv`` à part).

Usage :
    python src/nn_audit.py --exp all            # E5 + E7 + bootstrap + rapport
    python src/nn_audit.py --exp E5|E7|bootstrap|report
    python src/nn_audit.py --exp all --smoke    # version rapide (build/nn_smoke)
"""
from __future__ import annotations

import argparse
import math
import time
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

import evaluate as E
import features as F
import nn_experiments as NN

V2_RESULTS = NN.PROJECT_ROOT / "reports" / "v2" / "results"
AUDIT_REPORT = NN.PROJECT_ROOT / "reports" / "nn" / "audit_results.md"

E5_SEEDS = [42, 100, 200, 300, 400]           # seeds d'ensemble (réseaux s..s+4)
E7_EXTRA_SEEDS = [500, 600, 700, 800, 900]    # 5 ensembles v2 de plus (E7a)
BOOT_B = 2000
BOOT_SEED = 2026
MLP_KEY = "mlp__fs_basepolicy"
V2_ARM = "v2"

# Comparaisons du bootstrap D : (expérience, bras a, bras b) -> écart a − b.
BOOT_COMPARISONS = [
    ("E3", "embeddings_min10", "onehot_min10"),
    ("E1", "pos_weight=neg/pos", "pos_weight=1"),
    ("E1", "pos_weight=sqrt(neg/pos)", "pos_weight=1"),
]


# --------------------------------------------------------------------------- #
# Bras de E5
# --------------------------------------------------------------------------- #
def e5_arms() -> dict[str, dict[str, Any]]:
    """Bras de E5 : params d'``EmbeddingMLPClassifier`` + chauffe ``min_epochs``.

    ``refit_full=True`` et ``n_seeds=5`` partout (défauts de l'estimateur, comme
    le MLP v2 déployé)."""
    v2 = NN.retained_mlp_params()
    reco = dict(hidden_layers=[64], max_embedding_dim=8, learning_rate=1e-3, dropout=0.3,
                weight_decay=1e-4, pos_weight=1.0, batch_size=256, max_epochs=100,
                patience=15)
    common = dict(refit_full=True, n_seeds=5)
    return {
        V2_ARM: dict(params={**v2, **common}, min_epochs=0),
        "v2+chauffe10": dict(params={**v2, **common}, min_epochs=10),
        "v2+pos_weight1": dict(params={**v2, **common, "pos_weight": 1.0}, min_epochs=0),
        "v2+chauffe10+pos_weight1": dict(params={**v2, **common, "pos_weight": 1.0},
                                         min_epochs=10),
        "reco_journal": dict(params={**reco, **common}, min_epochs=10),
    }


def smoke_arm(arm: dict[str, Any]) -> dict[str, Any]:
    p = {**arm["params"], "max_epochs": 6, "patience": 2, "n_seeds": 2}
    return dict(params=p, min_epochs=min(arm["min_epochs"], 3))


# --------------------------------------------------------------------------- #
# Un fit : (bras, seed d'ensemble, fold)
# --------------------------------------------------------------------------- #
def fit_fold(arm_name: str, arm: dict[str, Any], seed: int, fold: int,
             tr: np.ndarray, va: np.ndarray, X: pd.DataFrame, y: pd.Series,
             cfg: dict[str, Any]) -> dict[str, Any]:
    pipe = NN.embedding_pipeline(X.columns, cfg, arm["params"], seed=seed,
                                 record_history=False, min_epochs=arm["min_epochs"])
    start = time.perf_counter()
    pipe.fit(X.iloc[tr], y.iloc[tr])
    seconds = time.perf_counter() - start
    proba = pipe.predict_proba(X.iloc[va])[:, 1]
    yv = y.iloc[va].to_numpy()
    return {"arm": arm_name, "seed": seed, "fold": fold, "n_train": len(tr), "n_val": len(va),
            "n_fraud_val": int(yv.sum()),
            "pr_auc": float(average_precision_score(yv, proba)),
            "roc_auc": float(roc_auc_score(yv, proba)),
            "best_epochs": " ".join(str(e) for e in pipe.named_steps["clf"].best_epochs_),
            "_proba": proba, "_policy": X["PolicyNumber"].iloc[va].to_numpy(), "_y": yv,
            "_seconds": seconds}


def run_cv_ensembles(plan: list[tuple[str, int]], arms: dict[str, dict[str, Any]],
                     cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Tous les fits (bras, seed, fold) du plan, en parallèle par processus."""
    X, y = NN.load_cv_frame(cfg)                 # <= 1995, assert_no_1996
    folds = list(E.make_splitter(cfg).split(X))
    tasks = [(a, s, f, tr, va) for a, s in plan for f, (tr, va) in enumerate(folds, start=1)]
    return Parallel(n_jobs=NN.N_JOBS)(
        delayed(fit_fold)(a, arms[a], s, f, tr, va, X, y, cfg) for a, s, f, tr, va in tasks)


def save_runs(tag: str, results: list[dict[str, Any]]) -> pd.DataFrame:
    """``<tag>_runs.csv`` (un fold par ligne), ``<tag>_predictions.csv.gz`` et durées."""
    runs = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                         for r in results])
    preds = pd.concat([pd.DataFrame({"arm": r["arm"], "seed": r["seed"], "fold": r["fold"],
                                     "PolicyNumber": r["_policy"], "y": r["_y"],
                                     "proba": r["_proba"]}) for r in results],
                      ignore_index=True)
    NN.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(NN.RESULTS_DIR / f"{tag}_runs.csv", index=False)
    preds.to_csv(NN.RESULTS_DIR / f"{tag}_predictions.csv.gz", index=False,
                 compression=NN.GZIP)
    NN.write_timings(tag, [{"variant": r["arm"], "seed": r["seed"], "fold": r["fold"],
                            "fit_seconds": round(r["_seconds"], 3)} for r in results])
    return runs


def ensemble_means(runs: pd.DataFrame) -> pd.DataFrame:
    """PR-AUC moyenne sur les 4 folds, par (bras, seed d'ensemble)."""
    return (runs.groupby(["arm", "seed"], sort=False)["pr_auc"].mean()
            .rename("cv_pr_auc").reset_index())


# --------------------------------------------------------------------------- #
# E5 — synthèse et plan 2x2
# --------------------------------------------------------------------------- #
def _diff(a: pd.Series, b: pd.Series) -> dict[str, float]:
    """Écart de deux moyennes indépendantes, son ES et le nombre d'ES."""
    d = float(a.mean() - b.mean())
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {"delta": d, "se": se, "n_se": d / se if se > 0 else float("nan")}


def e5_summary(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ens = ensemble_means(runs)
    by = {a: g.set_index("seed")["cv_pr_auc"] for a, g in ens.groupby("arm", sort=False)}
    ref = by[V2_ARM]
    rows = []
    for arm, vals in by.items():
        row = {"arm": arm, "n_ensembles": len(vals), "cv_pr_auc_mean": float(vals.mean()),
               "cv_pr_auc_std": float(vals.std(ddof=1)), "cv_pr_auc_min": float(vals.min()),
               "cv_pr_auc_max": float(vals.max())}
        if arm != V2_ARM:
            d = _diff(vals, ref)
            paired = (vals - ref.loc[vals.index]).mean()
            row.update({"delta_vs_v2": d["delta"], "se_diff": d["se"], "n_se": d["n_se"],
                        "delta_paired_seed": float(paired),
                        "verdict": ("dépasse v2 (> 2 ES)" if d["delta"] > 2 * d["se"]
                                    else "sous v2 (< −2 ES)" if d["delta"] < -2 * d["se"]
                                    else "non distinguable du bruit")})
        rows.append(row)
    summary = pd.DataFrame(rows)
    # Plan 2x2 : chauffe (0/10) x pos_weight (v2 / 1).
    cell = {(w, p): by[a] for a, w, p in [(V2_ARM, 0, 0), ("v2+chauffe10", 1, 0),
                                          ("v2+pos_weight1", 0, 1),
                                          ("v2+chauffe10+pos_weight1", 1, 1)] if a in by}
    fact = []
    if len(cell) == 4:
        n = len(cell[(0, 0)])
        var = {k: v.var(ddof=1) / n for k, v in cell.items()}
        m = {k: v.mean() for k, v in cell.items()}
        se_main = 0.5 * math.sqrt(sum(var.values()))
        se_int = math.sqrt(sum(var.values()))
        for name, est, se in [
            ("effet principal chauffe 10", 0.5 * (m[1, 0] + m[1, 1] - m[0, 0] - m[0, 1]), se_main),
            ("effet principal pos_weight=1", 0.5 * (m[0, 1] + m[1, 1] - m[0, 0] - m[1, 0]), se_main),
            ("interaction chauffe x pos_weight", (m[1, 1] - m[0, 1]) - (m[1, 0] - m[0, 0]), se_int),
        ]:
            fact.append({"effect": name, "estimate": float(est), "se": float(se),
                         "n_se": float(est / se) if se > 0 else float("nan")})
    return summary, pd.DataFrame(fact)


def run_e5(cfg: dict[str, Any], smoke: bool) -> None:
    arms = e5_arms()
    if smoke:
        arms = {k: smoke_arm(v) for k, v in arms.items()}
    seeds = E5_SEEDS[:2] if smoke else E5_SEEDS
    results = run_cv_ensembles([(a, s) for a in arms for s in seeds], arms, cfg)
    runs = save_runs("E5", results)
    summary, fact = e5_summary(runs)
    summary.to_csv(NN.RESULTS_DIR / "E5_summary.csv", index=False)
    fact.to_csv(NN.RESULTS_DIR / "E5_factorial.csv", index=False)
    print(summary.to_string(index=False))


# --------------------------------------------------------------------------- #
# E7 — distribution du MLP v2 et sensibilité de la règle 1-SE
# --------------------------------------------------------------------------- #
def run_e7(cfg: dict[str, Any], smoke: bool) -> None:
    arms = {V2_ARM: e5_arms()[V2_ARM]}
    if smoke:
        arms = {V2_ARM: smoke_arm(arms[V2_ARM])}
    extra = E7_EXTRA_SEEDS[:1] if smoke else E7_EXTRA_SEEDS
    results = run_cv_ensembles([(V2_ARM, s) for s in extra], arms, cfg)
    new = save_runs("E7", results)
    e5 = pd.read_csv(NN.RESULTS_DIR / "E5_runs.csv")
    runs = pd.concat([e5[e5["arm"] == V2_ARM], new], ignore_index=True)
    sel = selection_sensitivity(runs, cfg)
    sel.to_csv(NN.RESULTS_DIR / "E7_selection.csv", index=False)
    print(sel.to_string(index=False))


def selection_sensitivity(runs: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Repasse chaque ensemble MLP dans la règle v2 (``select_on_cv``).

    ``cv_folds.csv`` et ``fold_info.csv`` de la v2 sont LUS ; la substitution des
    scores du MLP se fait sur une copie en mémoire."""
    cv_folds = pd.read_csv(V2_RESULTS / "cv_folds.csv")
    fold_info = pd.read_csv(V2_RESULTS / "fold_info.csv")
    rows = []
    for seed, g in runs.groupby("seed", sort=False):
        g = g.sort_values("fold")
        cf = cv_folds.copy()
        mask = cf["model"] == MLP_KEY
        cf.loc[mask, "pr_auc"] = (cf.loc[mask, "fold"].map(g.set_index("fold")["pr_auc"])
                                  .to_numpy())
        out = E.select_on_cv(cf, fold_info, cfg)
        rf = next((c for c in out["comparisons"] if c["model_b"] == "rf__fs_basepolicy"), None)
        rows.append({"seed": int(seed), "mlp_cv_pr_auc": float(g["pr_auc"].mean()),
                     "mlp_rank_cv": int(1 + sum(v > out["cv_means"]["mlp"]
                                                for k, v in out["cv_means"].items()
                                                if k != "mlp")),
                     "best_cv": out["best_cv"], "retained_family": out["retained_family"],
                     "rf_within_one_se_of_best": (None if rf is None
                                                  else bool(rf["within_one_se"]))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# E6 — learning rate, capacité, refit (split pseudo 1994 -> 1995, réseaux seuls)
# --------------------------------------------------------------------------- #
E6_SEEDS = [42, 100, 200, 300, 400]


def e6_arms() -> list[dict[str, Any]]:
    """Un facteur à la fois autour de v2 ; chaque bras = un réseau seul par seed
    (``n_seeds=1``) : la remontée de la loss se lit réseau par réseau."""
    v2 = {**NN.retained_mlp_params(), "n_seeds": 1, "refit_full": True}
    arms = [dict(factor="référence", value="v2", params=v2)]
    for lr in (3e-4, 1e-3, 3e-3):
        arms.append(dict(factor="learning_rate", value=f"{lr:g}",
                         params={**v2, "learning_rate": lr}))
    for layers in ([16], [64], [128, 64]):
        arms.append(dict(factor="hidden_layers", value=str(layers),
                         params={**v2, "hidden_layers": layers}))
    arms.append(dict(factor="refit_full", value="False", params={**v2, "refit_full": False}))
    arms.append(dict(factor="pos_weight", value="1", params={**v2, "pos_weight": 1.0}))
    for a in arms:
        a["arm"] = "v2" if a["factor"] == "référence" else f"{a['factor']}={a['value']}"
    return arms


def fit_e6(arm: dict[str, Any], seed: int, frames: tuple, cfg: dict[str, Any]) -> dict[str, Any]:
    Xtr, ytr, Xte, yte = frames
    pipe = NN.embedding_pipeline(Xtr.columns, cfg, arm["params"], seed=seed, record_history=True)
    start = time.perf_counter()
    pipe.fit(Xtr, ytr)
    seconds = time.perf_counter() - start
    clf = pipe.named_steps["clf"]
    proba = pipe.predict_proba(Xte)[:, 1]
    train_p = pipe.predict_proba(Xtr)[:, 1]
    hist = pd.DataFrame(clf.history_, columns=NN.HISTORY_COLS)
    hist.insert(0, "arm", arm["arm"])
    return {"arm": arm["arm"], "factor": arm["factor"], "value": arm["value"], "seed": seed,
            "test_pr_auc": float(average_precision_score(yte, proba)),
            "test_roc_auc": float(roc_auc_score(yte, proba)),
            "test_mean_proba": float(proba.mean()),
            "train_pr_auc": float(average_precision_score(ytr, train_p)),
            "best_epoch": int(clf.best_epochs_[0]),
            "_hist": hist, "_proba": proba, "_seconds": seconds}


def run_e6(cfg: dict[str, Any], smoke: bool) -> None:
    frames = NN.load_pseudo_split(cfg)                 # 1994 / 1995, assert_no_1996
    arms = e6_arms()
    if smoke:
        for a in arms:
            a["params"] = {**a["params"], "max_epochs": 6, "patience": 2}
    seeds = E6_SEEDS[:2] if smoke else E6_SEEDS
    res = Parallel(n_jobs=NN.N_JOBS)(delayed(fit_e6)(a, s, frames, cfg)
                                     for a in arms for s in seeds)
    runs = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in res])
    hist = pd.concat([r["_hist"] for r in res], ignore_index=True)
    # Remontée de la loss de validation : dernière époque / minimum, par réseau.
    g = hist.groupby(["arm", "seed"], sort=False)["val_loss"]
    rise = (g.last() / g.min()).rename("val_loss_last_over_min").reset_index()
    runs = runs.merge(rise, on=["arm", "seed"], how="left")
    runs = runs.merge(hist.loc[g.idxmin(), ["arm", "seed", "epoch"]]
                      .rename(columns={"epoch": "epoch_val_loss_min"}), on=["arm", "seed"])
    summary = (runs.groupby(["arm", "factor", "value"], sort=False)
               .agg(n_runs=("seed", "size"), test_pr_auc_mean=("test_pr_auc", "mean"),
                    test_pr_auc_std=("test_pr_auc", "std"),
                    train_pr_auc_mean=("train_pr_auc", "mean"),
                    test_mean_proba_mean=("test_mean_proba", "mean"),
                    best_epoch_median=("best_epoch", "median"),
                    epoch_val_loss_min_median=("epoch_val_loss_min", "median"),
                    val_loss_rise_median=("val_loss_last_over_min", "median"),
                    val_loss_rise_max=("val_loss_last_over_min", "max"))
               .reset_index())
    summary = add_equal_epoch_columns(summary, hist)
    NN.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(NN.RESULTS_DIR / "E6_runs.csv", index=False)
    hist.to_csv(NN.RESULTS_DIR / "E6_history.csv", index=False)
    summary.to_csv(NN.RESULTS_DIR / "E6_summary.csv", index=False)
    policy = frames[2]["PolicyNumber"].to_numpy()
    yte = np.asarray(frames[3]).astype(int)
    pd.concat([pd.DataFrame({"arm": r["arm"], "seed": r["seed"], "PolicyNumber": policy, "y": yte,
                             "proba": r["_proba"]}) for r in res], ignore_index=True).to_csv(
        NN.RESULTS_DIR / "E6_predictions.csv.gz", index=False, compression=NN.GZIP)
    NN.write_timings("E6", [{"variant": r["arm"], "seed": r["seed"], "fold": "",
                             "fit_seconds": round(r["_seconds"], 3)} for r in res])
    plot_e6(hist, summary)
    print(summary.to_string(index=False))


E6_EXTRA_HORIZONS = (10, 15)       # H fixed in advance, besides H = shortest training
EQ_COLS = ["n_epochs_median", "h_min", "val_loss_rise_at_hmin_median",
           "val_loss_rise_at_h10_median", "val_loss_rise_at_h15_median"]


def equal_epoch_rise(hist: pd.DataFrame, horizon: int) -> pd.Series:
    """Validation-loss rise **at equal epoch**, one value per network (arm, seed).

    ``val_loss(epoch = H) / min(val_loss, epochs 1..H)``. Unlike "last epoch /
    minimum", every network is read at the same epoch H, so trainings that
    early stopping ended at different epochs are compared on the same footing.
    Every network must have run at least ``horizon`` epochs."""
    rows = {}
    for key, g in hist.groupby(["arm", "seed"], sort=False):
        g = g[g["epoch"] <= horizon]
        at_h = g.loc[g["epoch"] == horizon, "val_loss"]
        if len(at_h) != 1:
            raise ValueError(f"{key}: no unique epoch {horizon} in the history")
        rows[key] = float(at_h.iloc[0] / g["val_loss"].min())
    return pd.Series(rows, name=f"rise_h{horizon}").rename_axis(["arm", "seed"])


def add_equal_epoch_columns(summary: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """Adds to ``E6_summary`` the equal-epoch rises (median per arm) for H = the
    shortest training among all networks, H = 10 and H = 15, plus the median
    number of epochs per arm. Existing columns are left untouched; the new ones
    are (re)computed from the history only, so ``--exp E6stats`` and
    ``--exp E6`` give the same file."""
    out = summary.drop(columns=[c for c in EQ_COLS if c in summary.columns])
    n_epochs = hist.groupby(["arm", "seed"], sort=False)["epoch"].max()
    h_min = int(n_epochs.min())
    med = lambda r: r.groupby(level="arm", sort=False).median()  # noqa: E731
    cols = {"n_epochs_median": n_epochs.groupby(level="arm", sort=False).median(),
            "h_min": pd.Series(h_min, index=out["arm"].unique()),
            "val_loss_rise_at_hmin_median": med(equal_epoch_rise(hist, h_min))}
    for h in E6_EXTRA_HORIZONS:
        if h <= h_min:
            cols[f"val_loss_rise_at_h{h}_median"] = med(equal_epoch_rise(hist, h))
    for name, ser in cols.items():
        out[name] = out["arm"].map(ser).astype(float)
    out["h_min"] = out["h_min"].astype(int)
    return out


def run_e6_stats() -> None:
    """Recomputes the equal-epoch columns of ``E6_summary.csv`` from
    ``E6_history.csv``, without retraining any network."""
    hist = pd.read_csv(NN.RESULTS_DIR / "E6_history.csv")
    summary = add_equal_epoch_columns(pd.read_csv(NN.RESULTS_DIR / "E6_summary.csv"), hist)
    summary.to_csv(NN.RESULTS_DIR / "E6_summary.csv", index=False)
    print(summary[["arm"] + [c for c in EQ_COLS if c in summary]].to_string(index=False))


def plot_e6(hist: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Courbes médianes (sur les seeds) par bras : loss train/val (log), PR-AUC de
    validation, norme moyenne des gradients. Un panneau par facteur."""
    import matplotlib.pyplot as plt
    factors = ["learning_rate", "hidden_layers", "refit_full", "pos_weight"]
    fig, axes = plt.subplots(3, len(factors), figsize=(4.4 * len(factors), 9.5), squeeze=False,
                             sharex="col")
    for j, fac in enumerate(factors):
        arms = ["v2"] + summary.loc[summary["factor"] == fac, "arm"].tolist()
        for i, a in enumerate(arms):
            h = hist[hist["arm"] == a].groupby("epoch").median(numeric_only=True)
            h = h[hist[hist["arm"] == a].groupby("epoch").size() >= 3]    # >= 3 seeds en cours
            c = plt.get_cmap("tab10")(i)
            axes[0, j].plot(h.index, h["train_loss"], color=c, ls=":", lw=1.1)
            axes[0, j].plot(h.index, h["val_loss"], color=c, lw=1.6, label=a)
            axes[1, j].plot(h.index, h["val_pr_auc"], color=c, lw=1.4)
            axes[2, j].plot(h.index, h["grad_norm_mean"], color=c, lw=1.4)
        axes[0, j].set_yscale("log")
        axes[0, j].set_title(f"facteur : {fac}", fontsize=10)
        axes[0, j].legend(fontsize=7)
        axes[2, j].set_xlabel("époque")
    axes[0, 0].set_ylabel("loss BCE pondérée (log)\ntrain ··· / validation —")
    axes[1, 0].set_ylabel("PR-AUC de validation")
    axes[2, 0].set_ylabel("norme moyenne des gradients")
    fig.suptitle("E6 — autour de v2, un facteur à la fois (médiane de 5 réseaux seuls, "
                 "époques où ≥ 3 réseaux tournent encore), 1994 → 1995", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    NN.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(NN.FIGURES_DIR / "E6.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Bootstrap D
# --------------------------------------------------------------------------- #
def _stratified_idx(rng: np.random.Generator, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    return np.concatenate([rng.choice(pos, size=len(pos), replace=True),
                           rng.choice(neg, size=len(neg), replace=True)])


def bootstrap_comparison(preds: pd.DataFrame, a: str, b: str, n_boot: int,
                         seed: int) -> dict[str, Any]:
    """IC à 95 % de ``PR-AUC(a) − PR-AUC(b)`` (moyennes sur les seeds).

    - « seeds seules » : sinistres fixés, seeds rééchantillonnées avec remise ;
    - « seeds + sinistres » : en plus, sinistres de 1995 rééchantillonnés
      (stratifié, mêmes indices pour les deux bras, donc apparié)."""
    def matrix(variant: str) -> np.ndarray:
        w = preds[preds["variant"] == variant].pivot(index="PolicyNumber", columns="run_seed",
                                                     values="proba")
        return w.loc[order].to_numpy()
    first = preds[preds["variant"] == a]
    ylab = first.drop_duplicates("PolicyNumber").set_index("PolicyNumber")["y"]
    order = ylab.index.to_numpy()
    y = ylab.to_numpy().astype(int)
    pa, pb = matrix(a), matrix(b)
    na, nb = pa.shape[1], pb.shape[1]
    ap = lambda P, idx: np.array([average_precision_score(y[idx], P[idx, j])  # noqa: E731
                                  for j in range(P.shape[1])])
    full = np.arange(len(y))
    ap_a, ap_b = ap(pa, full), ap(pb, full)
    point = float(ap_a.mean() - ap_b.mean())
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    seeds_only, both = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        sa, sb = rng.integers(0, na, na), rng.integers(0, nb, nb)
        seeds_only[i] = ap_a[sa].mean() - ap_b[sb].mean()
        idx = _stratified_idx(rng, pos, neg)
        ra, rb = ap(pa, idx), ap(pb, idx)
        both[i] = ra[sa].mean() - rb[sb].mean()
    lo_s, hi_s = np.quantile(seeds_only, [0.025, 0.975])
    lo_b, hi_b = np.quantile(both, [0.025, 0.975])
    return {"arm_a": a, "arm_b": b, "n_seeds_a": na, "n_seeds_b": nb, "delta": point,
            "ci_seeds_low": float(lo_s), "ci_seeds_high": float(hi_s),
            "ci_seeds_claims_low": float(lo_b), "ci_seeds_claims_high": float(hi_b),
            "solid_gain": bool(lo_b > 0 or hi_b < 0)}


def fast_ap(y: np.ndarray, score: np.ndarray) -> float:
    """Average precision, same definition as ``sklearn.metrics.average_precision_score``
    (step-wise sum over distinct thresholds, ties grouped), vectorised for the
    bootstrap. Checked against scikit-learn in ``tests/test_nn_audit.py``."""
    order = np.argsort(-score, kind="mergesort")
    ys, ss = y[order], score[order]
    last = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]   # end of each threshold group
    tp = np.cumsum(ys)[last]
    precision = tp / (last + 1)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def bootstrap_e5(preds: pd.DataFrame, n_boot: int, seed: int,
                 ref: str = V2_ARM) -> pd.DataFrame:
    """95 % CIs of ``CV PR-AUC(arm) − CV PR-AUC(v2)`` for every E5 arm.

    CV PR-AUC of an arm = PR-AUC per (ensemble, fold), averaged over the folds
    then over the ensembles. Two CIs (percentiles):

    - "seeds only": claims fixed, the ensembles of each arm resampled with
      replacement (independently between arms);
    - "seeds + claims": in addition, the claims are resampled **within each
      fold**, stratified by class, with the same indices for all arms (paired).
    """
    arms = list(dict.fromkeys(preds["arm"]))
    folds = sorted(preds["fold"].unique())
    data = []                                   # per fold: y, {arm: matrix claims x seeds}
    for f in folds:
        pf = preds[preds["fold"] == f]
        y = (pf.drop_duplicates("PolicyNumber").set_index("PolicyNumber")["y"]
             .sort_index())
        mats = {a: (pf[pf["arm"] == a].pivot(index="PolicyNumber", columns="seed",
                                             values="proba").loc[y.index].to_numpy())
                for a in arms}
        data.append((y.to_numpy().astype(int), mats))
    n_ens = {a: data[0][1][a].shape[1] for a in arms}

    def per_seed(idx_by_fold: list[np.ndarray] | None) -> dict[str, np.ndarray]:
        """Mean over folds of the PR-AUC, one value per ensemble, for each arm."""
        out = {}
        for a in arms:
            vals = np.zeros(n_ens[a])
            for (y, mats), idx in zip(data, idx_by_fold or [None] * len(data)):
                yy = y if idx is None else y[idx]
                m = mats[a] if idx is None else mats[a][idx]
                vals += np.array([fast_ap(yy, m[:, j]) for j in range(n_ens[a])])
            out[a] = vals / len(data)
        return out

    full = per_seed(None)
    rng = np.random.default_rng(seed)
    strata = [(np.flatnonzero(y == 1), np.flatnonzero(y == 0)) for y, _ in data]
    seeds_only = {a: np.empty(n_boot) for a in arms if a != ref}
    both = {a: np.empty(n_boot) for a in arms if a != ref}
    for i in range(n_boot):
        pick = {a: rng.integers(0, n_ens[a], n_ens[a]) for a in arms}
        idx = [_stratified_idx(rng, pos, neg) for pos, neg in strata]
        res = per_seed(idx)
        for a in seeds_only:
            seeds_only[a][i] = full[a][pick[a]].mean() - full[ref][pick[ref]].mean()
            both[a][i] = res[a][pick[a]].mean() - res[ref][pick[ref]].mean()
    rows = []
    for a in seeds_only:
        lo_s, hi_s = np.quantile(seeds_only[a], [0.025, 0.975])
        lo_b, hi_b = np.quantile(both[a], [0.025, 0.975])
        rows.append({"arm_a": a, "arm_b": ref, "n_boot": n_boot, "n_ensembles_a": n_ens[a],
                     "n_ensembles_b": n_ens[ref], "n_folds": len(folds),
                     "delta": float(full[a].mean() - full[ref].mean()),
                     "ci_seeds_low": float(lo_s), "ci_seeds_high": float(hi_s),
                     "ci_seeds_claims_low": float(lo_b), "ci_seeds_claims_high": float(hi_b),
                     "solid_gain": bool(lo_b > 0 or hi_b < 0)})
    return pd.DataFrame(rows)


def run_bootstrap(smoke: bool) -> None:
    n_boot = 50 if smoke else BOOT_B
    rows = []
    for exp, a, b in BOOT_COMPARISONS:
        preds = pd.read_csv(NN.RESULTS_DIR / f"{exp}_predictions.csv.gz")
        r = bootstrap_comparison(preds, a, b, n_boot, BOOT_SEED)
        rows.append({"experiment": exp, "n_boot": n_boot, **r})
        print(f"[bootstrap] {exp} {a} − {b} : Δ={r['delta']:+.4f}  "
              f"seeds [{r['ci_seeds_low']:+.4f} ; {r['ci_seeds_high']:+.4f}]  "
              f"seeds+sinistres [{r['ci_seeds_claims_low']:+.4f} ; {r['ci_seeds_claims_high']:+.4f}]")
    pd.DataFrame(rows).to_csv(NN.RESULTS_DIR / "bootstrap_D.csv", index=False)
    # Claims bootstrap for E5 (pre-registration addendum, post-hoc).
    if (NN.RESULTS_DIR / "E5_predictions.csv.gz").exists():
        e5 = bootstrap_e5(pd.read_csv(NN.RESULTS_DIR / "E5_predictions.csv.gz"),
                          n_boot, BOOT_SEED)
        e5.to_csv(NN.RESULTS_DIR / "bootstrap_E5.csv", index=False)
        for _, r in e5.iterrows():
            print(f"[bootstrap E5] {r.arm_a} − {r.arm_b}: Δ={r.delta:+.4f}  "
                  f"seeds [{r.ci_seeds_low:+.4f}, {r.ci_seeds_high:+.4f}]  "
                  f"seeds+claims [{r.ci_seeds_claims_low:+.4f}, {r.ci_seeds_claims_high:+.4f}]")


# --------------------------------------------------------------------------- #
# Rapport auto-généré
# --------------------------------------------------------------------------- #
def _md_table(df: pd.DataFrame, cols: list[str], fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("—" if math.isnan(v) else format(v, fmt.get(c, ".4f")))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def generate_audit_report() -> None:
    R = NN.RESULTS_DIR
    parts = ["# Extension Neural Networks — résultats de l'audit (E5, E7, bootstrap D)\n",
             "> Fichier **auto-généré** par `src/nn_audit.py` ; chaque chiffre vient d'un "
             "CSV de `reports/nn/results/`. Protocole pré-enregistré : "
             "[`preregistration.md`](preregistration.md). 1996 n'est jamais chargé.\n"]
    if (R / "E5_summary.csv").exists():
        s = pd.read_csv(R / "E5_summary.csv")
        runs = pd.read_csv(R / "E5_runs.csv")
        info = runs.drop_duplicates("fold")[["fold", "n_train", "n_val", "n_fraud_val"]]
        parts += ["\n## E5 — configuration finale (CV ancrée ≤ 1995, 5 ensembles de 5 réseaux)\n",
                  "Folds (ordre de `PolicyNumber`) :\n",
                  _md_table(info, ["fold", "n_train", "n_val", "n_fraud_val"]), "",
                  "PR-AUC moyenne sur les 4 folds, moyenne ± écart-type **entre ensembles** "
                  "(source `E5_summary.csv`). Règle : un bras ne remplace v2 que s'il le "
                  "dépasse de plus de 2 ES, `ES = sqrt(σa²/5 + σb²/5)`.\n",
                  _md_table(s.fillna({"verdict": "référence"}),
                            ["arm", "n_ensembles", "cv_pr_auc_mean", "cv_pr_auc_std",
                             "cv_pr_auc_min", "cv_pr_auc_max", "delta_vs_v2", "se_diff",
                             "n_se", "delta_paired_seed", "verdict"],
                            {"n_se": ".1f"}), ""]
        if (R / "E5_factorial.csv").exists():
            f = pd.read_csv(R / "E5_factorial.csv")
            parts += ["**Plan 2×2** (bras 1 à 4, source `E5_factorial.csv`) :\n",
                      _md_table(f, ["effect", "estimate", "se", "n_se"], {"n_se": ".1f"}), ""]
        winners = s[s.get("verdict", pd.Series(dtype=str)) == "dépasse v2 (> 2 ES)"]
        parts.append("**Décision (règle pré-enregistrée).** " + (
            "Aucun bras ne dépasse v2 de plus de 2 ES : **on garde v2**."
            if winners.empty else
            f"Bras au-dessus de v2 de plus de 2 ES : {', '.join(winners['arm'])}. Piste v3, "
            "non évaluée sur 1996 ; le MLP comparé reste v2.") + "\n")
        parts.append("Rappel : v2 est **avantagé**, ses hyperparamètres ont été choisis sur "
                     "ces mêmes folds.\n")
    if (R / "bootstrap_E5.csv").exists():
        b5 = pd.read_csv(R / "bootstrap_E5.csv")
        b5["comparison"] = b5["arm_a"] + " − " + b5["arm_b"]
        b5["CI seeds only"] = b5.apply(
            lambda r: f"[{r.ci_seeds_low:+.4f}, {r.ci_seeds_high:+.4f}]", axis=1)
        b5["CI seeds + claims"] = b5.apply(
            lambda r: f"[{r.ci_seeds_claims_low:+.4f}, {r.ci_seeds_claims_high:+.4f}]", axis=1)
        b5["robust (CI excludes 0)"] = b5["solid_gain"].map({True: "yes", False: "no"})
        parts += ["\n### E5 — claims bootstrap (post-hoc, pre-registration addendum)\n",
                  f"B = {int(b5['n_boot'].iloc[0])} draws, seed {BOOT_SEED}. Statistic: CV "
                  "PR-AUC (mean over the 4 folds, then over the ensembles), gap with v2. "
                  "\"Seeds only\": the 5 ensembles of each arm resampled, claims fixed. "
                  "\"Seeds + claims\": in addition, claims resampled within each fold "
                  "(stratified by class, same indices for all arms). Source "
                  "`bootstrap_E5.csv`.\n",
                  _md_table(b5, ["comparison", "delta", "CI seeds only", "CI seeds + claims",
                                 "robust (CI excludes 0)"]), "",
                  "Reading: a gap whose seeds + claims CI excludes 0 is robust to seed and "
                  "claim noise, **within this protocol**. It is not a proof: v2 was tuned on "
                  "these same folds, and the bootstrap does not correct this bias.\n"]
    if (R / "E7_selection.csv").exists():
        sel = pd.read_csv(R / "E7_selection.csv")
        cv = pd.read_csv(V2_RESULTS / "cv_summary.csv").set_index("model")
        counts = sel["retained_family"].value_counts()
        best = sel["best_cv"].value_counts()
        parts += ["\n## E7 — robustesse de « MLP 1er en CV »\n",
                  f"**E7a.** {len(sel)} ensembles MLP v2 (seeds {', '.join(map(str, sel['seed']))}) : "
                  f"PR-AUC CV moyenne **{sel['mlp_cv_pr_auc'].mean():.4f}** "
                  f"(écart-type {sel['mlp_cv_pr_auc'].std(ddof=1):.4f}, de "
                  f"{sel['mlp_cv_pr_auc'].min():.4f} à {sel['mlp_cv_pr_auc'].max():.4f}). "
                  f"Valeur publiée (seed 42) : {cv.loc[MLP_KEY, 'pr_auc_mean']:.4f}. "
                  f"RF v2 (une seed) : {cv.loc['rf__fs_basepolicy', 'pr_auc_mean']:.4f}.\n",
                  "**E7b.** Règle 1-SE v2 rejouée avec les scores de chaque ensemble "
                  "(les autres familles gardent leur run v2 unique) :\n",
                  _md_table(sel, ["seed", "mlp_cv_pr_auc", "mlp_rank_cv", "best_cv",
                                  "retained_family", "rf_within_one_se_of_best"]), "",
                  "Meilleur en CV : " + ", ".join(f"`{k}` {v} fois" for k, v in best.items())
                  + ". Modèle retenu : "
                  + ", ".join(f"`{k}` {v} fois" for k, v in counts.items()) + ".\n",
                  "Lecture : documentée dans `reports/errata.md`. **Aucune resélection** : la "
                  "RF déployée reste celle de la v2.\n"]
    if (R / "bootstrap_D.csv").exists():
        b = pd.read_csv(R / "bootstrap_D.csv")
        b["comparaison"] = b["experiment"] + " : " + b["arm_a"] + " − " + b["arm_b"]
        b["IC seeds seules"] = b.apply(
            lambda r: f"[{r.ci_seeds_low:+.4f} ; {r.ci_seeds_high:+.4f}]", axis=1)
        b["IC seeds + sinistres"] = b.apply(
            lambda r: f"[{r.ci_seeds_claims_low:+.4f} ; {r.ci_seeds_claims_high:+.4f}]", axis=1)
        b["gain solide"] = b["solid_gain"].map({True: "oui", False: "non"})
        parts += ["\n## Bootstrap D — incertitude des écarts E1 et E3 (split 1994 → 1995)\n",
                  f"B = {int(b['n_boot'].iloc[0])} tirages. IC à 95 % (percentiles) de l'écart "
                  "de PR-AUC moyenne, en rééchantillonnant les seeds seules, puis les seeds "
                  "**et** les sinistres de 1995 (stratifié, apparié). « Gain solide » : l'IC "
                  "seeds + sinistres exclut 0.\n",
                  _md_table(b, ["comparaison", "delta", "IC seeds seules",
                                "IC seeds + sinistres", "gain solide"]), ""]
    if (R / "E6_summary.csv").exists():
        e6 = pd.read_csv(R / "E6_summary.csv")
        parts += ["\n## E6 — learning rate, capacité, refit (1994 → 1995, réseaux seuls)\n",
                  "Un facteur à la fois autour de v2 ; 5 réseaux seuls (`n_seeds=1`) par bras. "
                  "`val_loss_rise` = loss de validation à la dernière époque / son minimum "
                  "(par réseau). Source `E6_summary.csv`, figure `figures/E6.png`.\n",
                  "![E6](figures/E6.png)\n",
                  _md_table(e6, ["arm", "n_runs", "test_pr_auc_mean", "test_pr_auc_std",
                                 "train_pr_auc_mean", "test_mean_proba_mean",
                                 "best_epoch_median", "epoch_val_loss_min_median",
                                 "val_loss_rise_median", "val_loss_rise_max"],
                            {"n_runs": "d", "best_epoch_median": ".0f",
                             "epoch_val_loss_min_median": ".0f",
                             "val_loss_rise_median": ".1f", "val_loss_rise_max": ".1f"}), ""]
        if "val_loss_rise_at_hmin_median" in e6:
            h = int(e6["h_min"].iloc[0])
            eq = [c for c in ["n_epochs_median", "val_loss_rise_at_h10_median",
                              "val_loss_rise_at_h15_median", "val_loss_rise_at_hmin_median"]
                  if c in e6]
            parts += [f"**Rise at equal epoch** (post-hoc, second audit). The ratio above "
                      "compares trainings of different lengths (early stopping ends them at "
                      "different epochs). Here every network is read at the same epoch H: "
                      "`val_loss(H) / min(val_loss, epochs 1..H)`, median per arm. "
                      f"H = {h} is the shortest training among all networks; H = 10 and 15 "
                      "show that the reading does not depend on the choice of H. "
                      "Recomputed without retraining by `python src/nn_audit.py --exp E6stats`.\n",
                      _md_table(e6, ["arm"] + eq,
                                {"n_epochs_median": ".0f", **{c: ".2f" for c in eq[1:]}}),
                      "",
                      "Reading: at equal epoch, learning rate, capacity **and** `pos_weight` all "
                      "contribute to the rise. A one-factor-at-a-time design cannot split the "
                      "effect between the factors.\n"]
    if NN.TIMINGS_PATH.exists():
        t = pd.read_csv(NN.TIMINGS_PATH)
        g = (t.groupby(["experiment", "variant"], sort=False)["fit_seconds"]
             .agg(["count", "median", "sum"]).reset_index())
        m = t.iloc[0]
        parts += ["\n## Durées de fit (constat L)\n",
                  f"Source `timings.csv` ({m['machine']}, Python {m['python']}, torch "
                  f"{m['torch']}, {m['n_jobs']} processus en parallèle, torch à 1 thread). "
                  "Pour E5 et E7, un fit = un ensemble de 5 réseaux (avec refit) sur un fold. "
                  "Durées indicatives, variables d'une exécution à l'autre.\n",
                  _md_table(g.rename(columns={"count": "n_fits", "median": "médiane (s)",
                                              "sum": "total (s)"}),
                            ["experiment", "variant", "n_fits", "médiane (s)", "total (s)"],
                            {"médiane (s)": ".1f", "total (s)": ".0f"}), ""]
    AUDIT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    path = (NN.SMOKE_DIR / "audit_results.md") if NN.RESULTS_DIR != \
        NN.PROJECT_ROOT / "reports" / "nn" / "results" else AUDIT_REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Rapport d'audit régénéré : {path.relative_to(NN.PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extension NN — expériences d'audit.")
    parser.add_argument("--exp", default="all",
                        help="E5|E6|E6stats|E7|bootstrap|report|all")
    parser.add_argument("--smoke", action="store_true", help="version rapide (build/nn_smoke)")
    args = parser.parse_args()
    cfg = F.load_config(NN.CONFIG_PATH)
    if args.smoke:
        NN.use_smoke_outputs()
    if args.exp in ("E5", "all"):
        run_e5(cfg, args.smoke)
    if args.exp in ("E7", "all"):
        run_e7(cfg, args.smoke)
    if args.exp in ("E6", "all"):
        run_e6(cfg, args.smoke)
    if args.exp == "E6stats":
        run_e6_stats()
    if args.exp in ("bootstrap", "all"):
        run_bootstrap(args.smoke)
    generate_audit_report()


if __name__ == "__main__":
    main()
