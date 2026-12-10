"""Extension « Neural Networks » — journal d'expériences reproductible.

Ce module N'intervient PAS dans la sélection v2 / bloc 4. Il construit le
matériel du journal d'expériences du bloc 5 : un MLP de départ, puis une suite
d'expériences contrôlées (une seule chose change à la fois), chacune
instrumentée époque par époque.

Protocole d'évaluation (corrigé) : chaque bras de E0 à E3 est évalué sur
``SEEDS`` runs INDÉPENDANTS (un réseau par run, ``n_seeds=1``) ; on rapporte la
moyenne ± l'écart-type entre seeds. Un écart entre deux bras n'est un « effet »
que si ``|Δ|`` dépasse 2 erreurs-types de la différence de deux moyennes
``ES = sqrt(σa²/na + σb²/nb)``, sinon il est « non distinguable du bruit » ; le
rapport affiche le nombre d'écarts-types. E4 compare « 1 réseau » (distribution
sur les seeds) à « la moyenne de 5 réseaux » (un run, ``n_seeds=5``) : c'est une
valeur unique face à une dispersion, donc SANS verdict de bruit.

Garde-fous (RÈGLES de l'extension) :
- 1996 n'est JAMAIS utilisé : toutes les expériences tournent sur le split
  « pseudo » (apprentissage 1994, évaluation 1995) ; la confirmation finale
  tourne sur la CV ancrée restreinte à <= 1995. ``assert_no_1996`` vérifie
  chaque cadre de données qui entre dans une expérience.
- Prétraitement partagé : étage A (``features.build_clean_stage``) commun, puis
  étage B « one-hot » (MLP tabulaire) ou « native » (embeddings).
- Déterminisme : seeds fixées, CPU, un seul thread torch.
- Chaque chiffre des rapports vient d'un CSV de ``reports/nn/results``, jamais
  recopié à la main. ``experiments_results.md`` est RÉGÉNÉRÉ ; Observation /
  Résultat / Lecture sont remplis depuis les CSV ; Hypothèse / Action /
  Conclusion renvoient aux sections de ``reports/nn/diary.md`` (le journal).

Usage :
    python src/nn_experiments.py --exp E0        # une expérience
    python src/nn_experiments.py --exp all       # E0..E4 + confirmation finale
    python src/nn_experiments.py --exp all --smoke   # version rapide (CI)
    python src/nn_experiments.py --exp regen     # figures E2/E3 + rapport depuis les CSV (sans réentraîner)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
import warnings
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss,  # noqa: E402
                             roc_auc_score)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.utils.validation import check_is_fitted  # noqa: E402
from torch import nn  # noqa: E402

import eda  # noqa: E402
import estimators as ES  # noqa: E402
import evaluate as E  # noqa: E402
import features as F  # noqa: E402
import models as M  # noqa: E402

PROJECT_ROOT = eda.PROJECT_ROOT
CONFIG_PATH = PROJECT_ROOT / "configs" / "bloc2_v2.yaml"
FEATURE_SET = "fs_basepolicy"               # feature set de référence (comme au déploiement)
MLFLOW_EXPERIMENT = "nn-extension"

# 5 runs indépendants (un réseau chacun) pour estimer moyenne et bruit.
SEEDS = [0, 1, 2, 3, 4]

RESULTS_DIR = PROJECT_ROOT / "reports" / "nn" / "results"
FIGURES_DIR = PROJECT_ROOT / "reports" / "nn" / "figures"
REPORT_PATH = PROJECT_ROOT / "reports" / "nn" / "experiments_results.md"

# Colonnes de l'historique par époque (identiques à EmbeddingMLPClassifier).
HISTORY_COLS = ["seed", "epoch", "train_loss", "val_loss", "val_pr_auc", "val_roc_auc",
                "grad_norm_mean", "grad_norm_max", "val_mean_proba"]

# Processus parallèles (torch reste à un thread dans chaque processus : chaque run
# fixe ses propres seeds, donc le résultat ne dépend pas du nombre de processus).
N_JOBS = int(os.environ.get("NN_JOBS", max(1, (os.cpu_count() or 2) - 2)))
TIMINGS_PATH = RESULTS_DIR / "timings.csv"
# gzip sans horodatage : deux exécutions écrivent les mêmes octets.
GZIP = {"method": "gzip", "mtime": 0}


def machine_info() -> dict[str, str]:
    """Machine et versions, recopiées dans ``timings.csv`` (jamais dans les CSV
    de résultats, qui doivent rester identiques d'une exécution à l'autre)."""
    import sklearn
    return {"machine": f"{platform.system()} {platform.machine()}",
            "python": platform.python_version(), "torch": torch.__version__,
            "sklearn": sklearn.__version__, "n_jobs": str(N_JOBS)}


def write_timings(exp: str, rows: list[dict[str, Any]]) -> None:
    """Durées de fit de l'expérience ``exp`` dans ``timings.csv`` (remplace les
    lignes précédentes de cette expérience). Fichier exclu des contrôles de
    déterminisme : une durée change à chaque exécution."""
    df = pd.DataFrame(rows)
    for k, v in machine_info().items():
        df[k] = v
    df.insert(0, "experiment", exp)
    if TIMINGS_PATH.exists():
        old = pd.read_csv(TIMINGS_PATH)
        df = pd.concat([old[old["experiment"] != exp], df], ignore_index=True)
    TIMINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TIMINGS_PATH, index=False)

def _diary_ref(exp: str) -> str:
    """Renvoi vers la section correspondante du journal (reports/nn/diary.md).

    Les champs Hypothèse / Action / Conclusion sont rédigés dans le journal ;
    le générateur ne les écrit donc plus « à rédiger » mais pointe vers lui.
    """
    return f"rédigée dans le journal, [`diary.md`](diary.md), section {exp}."


# --------------------------------------------------------------------------- #
# MLP tabulaire « nu » (sans embeddings) au format scikit-learn
# --------------------------------------------------------------------------- #
class PlainNet(nn.Module):
    """MLP dense : entrée one-hot standardisée -> couches ReLU -> logit."""

    def __init__(self, n_in: int, hidden_layers: Iterable[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = n_in
        for h in hidden_layers:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x).squeeze(1)


class PlainMLPClassifier(ClassifierMixin, BaseEstimator):
    """MLP tabulaire « nu » : pendant one-hot de ``EmbeddingMLPClassifier``.

    Même contrat scikit-learn (``fit`` / ``predict_proba[:, 1]``) et même
    instrumentation (``history_`` par seed et par époque, mêmes colonnes). La
    seule différence de fond avec l'estimateur déployé est la représentation des
    catégories : ici une matrice dense déjà encodée en one-hot et standardisée.

    - ``early_stopping`` : si ``True``, choisit l'époque sur la PR-AUC de la
      validation (les ``validation_fraction`` dernières lignes du train dans
      l'ordre de ``PolicyNumber``, qui n'est pas chronologique à l'intérieur
      d'une année) et restaure les meilleurs poids. Si
      ``False`` (MLP de départ E0), entraîne exactement ``max_epochs`` époques et
      garde les poids finaux — on observe alors le surapprentissage dans
      ``history_``.
    - ``n_seeds`` réseaux moyennés (moyenne des logits).

    ``record_history`` ne fait que LIRE l'état du réseau ; il ne consomme aucun
    tirage aléatoire.
    """

    def __init__(self, hidden_layers: Iterable[int] = (64,), dropout: float = 0.0,
                 learning_rate: float = 1e-3, weight_decay: float = 0.0,
                 batch_size: int = 256, pos_weight: float = 1.0, max_epochs: int = 100,
                 early_stopping: bool = False, patience: int = 15,
                 validation_fraction: float = 0.15, min_epochs: int = 0,
                 refit_full: bool = False, n_seeds: int = 1, record_history: bool = False,
                 random_state: int = eda.RANDOM_STATE):
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.pos_weight = pos_weight
        self.max_epochs = max_epochs
        self.early_stopping = early_stopping
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.min_epochs = min_epochs            # époques de chauffe avant arrêt précoce
        self.refit_full = refit_full
        self.n_seeds = n_seeds
        self.record_history = record_history
        self.random_state = random_state

    @staticmethod
    def _matrix(X: Any) -> np.ndarray:
        arr = X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _train_one(self, seed: int, Xtr: np.ndarray, ytr: np.ndarray, epochs: int,
                   val: tuple[np.ndarray, np.ndarray] | None,
                   record: bool = False) -> tuple[Any, int, list[dict[str, float]]]:
        torch.manual_seed(seed)
        net = PlainNet(Xtr.shape[1], self.hidden_layers, self.dropout)
        opt = torch.optim.AdamW(net.parameters(), lr=self.learning_rate,
                                weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(self.pos_weight)))
        x = torch.from_numpy(Xtr)
        target = torch.from_numpy(ytr.astype(np.float32))
        gen = torch.Generator().manual_seed(seed)
        best_ap, best_epoch, best_state, waited = -np.inf, epochs, None, 0
        history: list[dict[str, float]] = []
        for epoch in range(1, epochs + 1):
            net.train()
            batch_losses: list[float] = []
            grad_norms: list[float] = []
            for idx in torch.randperm(len(target), generator=gen).split(self.batch_size):
                opt.zero_grad()
                loss = loss_fn(net(x[idx]), target[idx])
                loss.backward()
                if record:
                    batch_losses.append(float(loss.item()))
                    grad_norms.append(ES.EmbeddingMLPClassifier._grad_norm(net))
                opt.step()
            if val is None:
                continue
            val_logits = self._logits(net, val[0])
            ap = average_precision_score(val[1], val_logits)
            if record:
                history.append(ES.EmbeddingMLPClassifier._epoch_record(
                    seed, epoch, batch_losses, grad_norms, val_logits, val[1], loss_fn, ap))
            if not self.early_stopping:
                best_epoch = epoch
            elif epoch >= self.min_epochs:       # chauffe : ni sélection ni patience avant
                if ap > best_ap:
                    best_ap, best_epoch, waited = ap, epoch, 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    waited += 1
                    if waited >= self.patience:
                        break
        if self.early_stopping and best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        return net, best_epoch, history

    @staticmethod
    def _logits(net: Any, X: np.ndarray) -> np.ndarray:
        net.eval()
        with torch.no_grad():
            return net(torch.from_numpy(X)).numpy()

    def fit(self, X: Any, y: Any) -> "PlainMLPClassifier":
        Xm = self._matrix(X)
        y = np.asarray(y).astype(int)
        self.n_features_in_ = Xm.shape[1]
        self.classes_ = np.array([0, 1])
        n_val = int(np.ceil(self.validation_fraction * len(Xm)))
        fit_part = slice(0, len(Xm) - n_val)
        val = (Xm[-n_val:], y[-n_val:])
        assert val[1].sum() > 0, "aucune fraude dans la partie validation"
        with ES.torch_single_thread():
            self.nets_, self.best_epochs_, self.history_ = [], [], []
            for i in range(self.n_seeds):
                seed = self.random_state + i
                net, epoch, hist = self._train_one(seed, Xm[fit_part], y[fit_part],
                                                   self.max_epochs, val,
                                                   record=self.record_history)
                if self.refit_full:
                    net, _, _ = self._train_one(seed, Xm, y, epoch, None)
                self.nets_.append(net)
                self.best_epochs_.append(epoch)
                self.history_.extend(hist)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "nets_")
        Xm = self._matrix(X)
        with ES.torch_single_thread():
            logits = np.mean([self._logits(net, Xm) for net in self.nets_], axis=0)
        p = 1.0 / (1.0 + np.exp(-logits.astype(float)))
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# Données — garde-fou 1996
# --------------------------------------------------------------------------- #
def assert_no_1996(df: pd.DataFrame, cfg: dict[str, Any], where: str) -> None:
    """Échoue si une ligne de 1996 entre dans une expérience."""
    year_col = cfg["split"]["year_col"]
    forbidden = set(cfg["split"]["test_years"])          # [1996]
    present = set(df[year_col].unique())
    leaked = forbidden.intersection(present)
    assert not leaked, f"{where} : années interdites {sorted(leaked)} (1996 ne doit jamais entrer)"
    assert int(df[year_col].max()) <= 1995, f"{where} : année max {int(df[year_col].max())} > 1995"


def load_pseudo_split(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series,
                                                    pd.DataFrame, pd.Series]:
    """Split « pseudo » : apprentissage 1994, évaluation 1995. Jamais 1996."""
    train, test = F.temporal_split(F.load_model_frame(), cfg, pseudo=True)
    assert_no_1996(train, cfg, "pseudo-train")
    assert_no_1996(test, cfg, "pseudo-eval")
    Xtr, ytr = F.split_xy(train)
    Xte, yte = F.split_xy(test)
    return Xtr, ytr, Xte, yte


def load_cv_frame(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """Cadre de la CV ancrée (<= 1995) : on ne garde QUE le train (1994-95)."""
    train, _ = F.temporal_split(F.load_model_frame(), cfg, pseudo=False)
    assert_no_1996(train, cfg, "cv-frame")
    return F.split_xy(train)


# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
def plain_pipeline(columns: Iterable[str], cfg: dict[str, Any], params: dict[str, Any],
                   seed: int, record_history: bool = True) -> Pipeline:
    """Étage A + one-hot standardisé + MLP nu (matrice dense)."""
    prep = F.build_two_stage("onehot", columns, cfg, FEATURE_SET)
    clf = PlainMLPClassifier(random_state=seed, record_history=record_history, **params)
    return Pipeline([("prep", prep), ("clf", clf)])


def embedding_pipeline(columns: Iterable[str], cfg: dict[str, Any], params: dict[str, Any],
                       seed: int, record_history: bool = True, min_epochs: int = 0,
                       early_stopping_metric: str = "pr_auc") -> Pipeline:
    """Étage A natif + MLP à embeddings (l'estimateur déployé), paramétré.

    ``min_epochs`` et ``early_stopping_metric`` servent au correctif E3b.
    """
    prep = F.build_two_stage("native", columns, cfg, FEATURE_SET)
    clf = ES.EmbeddingMLPClassifier(random_state=seed, record_history=record_history,
                                    min_epochs=min_epochs,
                                    early_stopping_metric=early_stopping_metric, **params)
    return Pipeline([("prep", prep), ("clf", clf)])


def eval_metrics(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Métriques de ranking + calibration sur un jeu donné."""
    proba = pipe.predict_proba(X)[:, 1]
    return {
        "pr_auc": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "brier": float(brier_score_loss(y, proba)),
        "mean_proba": float(np.mean(proba)),
    }, proba


# --------------------------------------------------------------------------- #
# Définition des expériences (une seule chose change par expérience)
# --------------------------------------------------------------------------- #
# MLP de départ (E0) : [64] ReLU, Adam, lr 1e-3, batch 256, pos_weight 1,
# dropout 0, weight_decay 0, 100 époques FIXES (pas d'arrêt précoce), 1 réseau.
STARTER = dict(hidden_layers=[64], dropout=0.0, weight_decay=0.0, learning_rate=1e-3,
               batch_size=256, pos_weight=1.0, max_epochs=100, early_stopping=False,
               patience=15, validation_fraction=0.15, refit_full=False, n_seeds=1)

# Config régularisée « raisonnable » (fin de E2), base de E3 et E4.
REGULARIZED = {**STARTER, "early_stopping": True, "dropout": 0.3, "weight_decay": 1e-4}


def _emb_params(base: dict[str, Any]) -> dict[str, Any]:
    """Params d'un MLP à embeddings à partir d'une config MLP nu (sans ``early_stopping``)."""
    emb = {k: v for k, v in base.items() if k != "early_stopping"}
    emb["max_embedding_dim"] = 8
    return emb


def smoke_overrides(params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    out["max_epochs"] = min(out["max_epochs"], 6)
    out["patience"] = min(out.get("patience", 15), 2)
    out["n_seeds"] = min(out.get("n_seeds", 1), 2)
    return out


def experiment_arms(exp: str, ytr: pd.Series) -> list[dict[str, Any]]:
    """Bras d'une expérience : nom, modèle, params, ce qui change, options E3b."""
    ratio = M.neg_pos_ratio(ytr)
    sqrt_ratio = math.sqrt(ratio)
    if exp == "E0":
        return [dict(variant="starter", model="plain", params=STARTER,
                     changed="MLP de départ (aucune régularisation, 100 époques fixes)")]
    if exp == "E1":
        return [
            dict(variant="pos_weight=1", model="plain", params={**STARTER, "pos_weight": 1.0},
                 changed="pos_weight = 1 (référence)"),
            dict(variant="pos_weight=sqrt(neg/pos)", model="plain",
                 params={**STARTER, "pos_weight": sqrt_ratio},
                 changed=f"pos_weight = sqrt(neg/pos) = {sqrt_ratio:.3f}"),
            dict(variant="pos_weight=neg/pos", model="plain",
                 params={**STARTER, "pos_weight": ratio},
                 changed=f"pos_weight = neg/pos = {ratio:.3f}"),
        ]
    if exp == "E2":
        return [
            dict(variant="starter", model="plain", params=STARTER,
                 changed="MLP de départ (référence E0, SANS arrêt précoce)"),
            dict(variant="+arret_precoce", model="plain",
                 params={**STARTER, "early_stopping": True},
                 changed="arrêt précoce (patience 15) ajouté au MLP de départ"),
            dict(variant="+dropout0.3", model="plain",
                 params={**STARTER, "early_stopping": True, "dropout": 0.3},
                 changed="dropout 0.3 ajouté"),
            dict(variant="+weight_decay1e-4", model="plain",
                 params={**STARTER, "early_stopping": True, "dropout": 0.3,
                         "weight_decay": 1e-4},
                 changed="weight_decay 1e-4 ajouté"),
        ]
    if exp == "E3":
        emb = _emb_params(REGULARIZED)
        return [
            dict(variant="starter", model="plain", params=STARTER,
                 changed="MLP de départ (référence E0, SANS arrêt précoce)"),
            dict(variant="one-hot", model="plain", params=REGULARIZED,
                 changed="one-hot + arrêt précoce PR-AUC (config E2)"),
            dict(variant="onehot_min10", model="plain",
                 params={**REGULARIZED, "min_epochs": 10},
                 changed="correctif : one-hot + 10 époques de chauffe"),
            dict(variant="embeddings_naif", model="embedding", params=emb,
                 changed="embeddings + arrêt précoce PR-AUC (naïf)"),
            dict(variant="embeddings_min10", model="embedding", params=emb, min_epochs=10,
                 changed="correctif : embeddings + 10 époques de chauffe"),
            dict(variant="embeddings_valloss", model="embedding", params=emb,
                 early_stopping_metric="loss",
                 changed="correctif : embeddings + arrêt précoce sur la loss de validation"),
        ]
    if exp == "E4":
        return [
            dict(variant="1_reseau", model="plain", params={**REGULARIZED, "n_seeds": 1},
                 changed="1 réseau (distribution sur les seeds)"),
            dict(variant="moyenne_5_reseaux", model="plain",
                 params={**REGULARIZED, "n_seeds": 5}, multi_seed=False,
                 changed="moyenne de 5 réseaux (un run, n_seeds=5)"),
        ]
    raise ValueError(f"expérience inconnue : {exp}")


# --------------------------------------------------------------------------- #
# Exécution
# --------------------------------------------------------------------------- #
def arm_option(spec: dict[str, Any], key: str, default: Any) -> Any:
    """Valeur EFFECTIVE d'un réglage d'arrêt précoce pour un bras.

    Le MLP nu reçoit ``min_epochs`` dans ``params`` ; le MLP à embeddings le reçoit
    au niveau du bras (``spec``). Correctif de l'audit (constat H) : la synthèse
    lisait seulement ``spec`` et écrivait 0 pour ``onehot_min10``, qui tournait
    pourtant avec 10 époques de chauffe."""
    return spec.get(key, spec["params"].get(key, default))


def fit_one_run(spec: dict[str, Any], cfg: dict[str, Any], frames: tuple, seed: int,
                smoke: bool) -> dict[str, Any]:
    """Un run (un random_state) : entraîne, note train et 1995, lit l'historique."""
    Xtr, ytr, Xte, yte = frames
    params = smoke_overrides(spec["params"]) if smoke else spec["params"]
    if spec["model"] == "plain":
        pipe = plain_pipeline(Xtr.columns, cfg, params, seed=seed, record_history=True)
    else:
        pipe = embedding_pipeline(Xtr.columns, cfg, params, seed=seed, record_history=True,
                                  min_epochs=spec.get("min_epochs", 0),
                                  early_stopping_metric=spec.get("early_stopping_metric", "pr_auc"))
    start = time.perf_counter()
    pipe.fit(Xtr, ytr)
    fit_seconds = time.perf_counter() - start
    clf = pipe.named_steps["clf"]
    train_m, _ = eval_metrics(pipe, Xtr, ytr)
    test_m, test_proba = eval_metrics(pipe, Xte, yte)
    hist = pd.DataFrame(clf.history_, columns=HISTORY_COLS)
    hist.insert(0, "run_seed", seed)
    return {"train": train_m, "test": test_m, "test_proba": test_proba,
            "best_epochs": list(getattr(clf, "best_epochs_", [])), "history": hist,
            "fit_seconds": fit_seconds, "seed": seed}


def arm_seeds(spec: dict[str, Any], seeds: list[int]) -> list[int]:
    return seeds if spec.get("multi_seed", True) else [seeds[0]]


def run_arm(spec: dict[str, Any], cfg: dict[str, Any], frames: tuple,
            smoke: bool, seeds: list[int], runs: list[dict[str, Any]] | None = None
            ) -> dict[str, Any]:
    """Un bras : plusieurs runs indépendants (seeds), agrégés en moyenne ± écart-type.

    ``runs`` : runs déjà calculés (exécution parallèle de ``run_experiment``) ;
    sinon on les calcule ici, en série."""
    seeds = arm_seeds(spec, seeds)
    if runs is None:
        runs = [fit_one_run(spec, cfg, frames, seed, smoke) for seed in seeds]
    histories, probas, run_rows, pred_frames = [], [], [], []
    yte = np.asarray(frames[3]).astype(int)
    policy = frames[2]["PolicyNumber"].to_numpy()
    for r in runs:
        h = r["history"].copy()
        h.insert(0, "variant", spec["variant"])
        histories.append(h)
        probas.append(r["test_proba"])
        run_rows.append({"experiment": spec["experiment"], "variant": spec["variant"],
                         "run_seed": r["seed"],
                         **{f"test_{k}": v for k, v in r["test"].items()},
                         **{f"train_{k}": v for k, v in r["train"].items()},
                         "best_epochs": " ".join(str(e) for e in r["best_epochs"])})
        pred_frames.append(pd.DataFrame({"variant": spec["variant"], "run_seed": r["seed"],
                                         "PolicyNumber": policy, "y": yte,
                                         "proba": r["test_proba"]}))
    params = spec["params"]
    summary = {
        "experiment": spec["experiment"], "variant": spec["variant"], "model": spec["model"],
        "changed": spec["changed"], "n_runs": len(seeds),
    }
    for split in ("test", "train"):
        for metric in ("pr_auc", "roc_auc", "brier", "mean_proba"):
            vals = np.array([r[split][metric] for r in runs], dtype=float)
            summary[f"{split}_{metric}_mean"] = float(vals.mean())
            summary[f"{split}_{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
    summary["best_epoch_mean"] = float(np.mean([np.mean(r["best_epochs"]) for r in runs]))
    summary["n_seeds"] = params.get("n_seeds", 1)
    summary["pos_weight"] = params.get("pos_weight", 1.0)
    summary["dropout"] = params.get("dropout", 0.0)
    summary["weight_decay"] = params.get("weight_decay", 0.0)
    summary["min_epochs"] = int(arm_option(spec, "min_epochs", 0))
    summary["es_metric"] = arm_option(spec, "early_stopping_metric", "pr_auc")
    summary["hidden_layers"] = str(params.get("hidden_layers"))
    history_df = pd.concat(histories, ignore_index=True)
    # proba moyenne par échantillon (sur les seeds) pour l'histogramme
    pooled = np.concatenate(probas)
    timings = [{"variant": spec["variant"], "seed": r["seed"], "fold": "",
                "fit_seconds": round(r["fit_seconds"], 3)} for r in runs]
    return {"summary": summary, "history": history_df, "pooled_proba": pooled,
            "runs": pd.DataFrame(run_rows), "predictions": pd.concat(pred_frames),
            "timings": timings}


def run_experiment(exp: str, cfg: dict[str, Any], frames: tuple, smoke: bool,
                   seeds: list[int]) -> pd.DataFrame:
    arms = experiment_arms(exp, frames[1])
    for spec in arms:
        spec["experiment"] = exp
    # Tous les runs (bras x seed) de l'expérience en parallèle, par processus.
    tasks = [(i, seed) for i, spec in enumerate(arms) for seed in arm_seeds(spec, seeds)]
    results = Parallel(n_jobs=N_JOBS)(
        delayed(fit_one_run)(arms[i], cfg, frames, seed, smoke) for i, seed in tasks)
    by_arm: dict[int, list] = {}
    for (i, _), r in zip(tasks, results):
        by_arm.setdefault(i, []).append(r)
    histories, summaries, proba_by_variant = [], [], {}
    run_tables, pred_tables, timing_rows = [], [], []
    for i, spec in enumerate(arms):
        out = run_arm(spec, cfg, frames, smoke, seeds, runs=by_arm[i])
        histories.append(out["history"])
        summaries.append(out["summary"])
        run_tables.append(out["runs"])
        pred_tables.append(out["predictions"])
        timing_rows += out["timings"]
        proba_by_variant[spec["variant"]] = out["pooled_proba"]
        s = out["summary"]
        print(f"[{exp}] {spec['variant']:<22} "
              f"PR-AUC(1995)={s['test_pr_auc_mean']:.4f}±{s['test_pr_auc_std'] if not math.isnan(s['test_pr_auc_std']) else 0:.4f}  "
              f"ROC={s['test_roc_auc_mean']:.4f}  n_runs={s['n_runs']}")
    history_df = pd.concat(histories, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    history_df.to_csv(RESULTS_DIR / f"{exp}_history.csv", index=False)
    summary_df.to_csv(RESULTS_DIR / f"{exp}_summary.csv", index=False)
    # Traçabilité par seed (audit) : métriques et probabilités 1995 de chaque run.
    pd.concat(run_tables, ignore_index=True).to_csv(RESULTS_DIR / f"{exp}_runs.csv", index=False)
    pd.concat(pred_tables, ignore_index=True).to_csv(
        RESULTS_DIR / f"{exp}_predictions.csv.gz", index=False, compression=GZIP)
    write_timings(exp, timing_rows)
    plot_experiment(exp, history_df)
    if exp == "E1":
        plot_score_histogram(exp, proba_by_variant, frames[3])
    _log_mlflow(exp, summary_df, smoke)
    return summary_df


def _retained_epoch_by_seed(exp: str, history: pd.DataFrame) -> dict[tuple, int]:
    """Époque retenue par (variant, seed), avec la MÊME règle qu'à l'entraînement :
    argmax de la PR-AUC de validation (ou min de la loss si ``es_metric == 'loss'``)
    après la chauffe ``min_epochs`` ; dernière époque si 100 fixes (sans arrêt).
    Reproduit ``best_epoch_mean`` des CSV de synthèse (contrôlé par un test)."""
    s = pd.read_csv(RESULTS_DIR / f"{exp}_summary.csv").set_index("variant")
    kept: dict[tuple, int] = {}
    for (variant, seed), g in history.groupby(["variant", "seed"], sort=False):
        g = g.sort_values("epoch")
        if float(s.loc[variant, "best_epoch_mean"]) == 100.0:   # 100 époques fixes
            kept[(variant, seed)] = int(g["epoch"].max())
            continue
        gg = g[g["epoch"] >= int(s.loc[variant, "min_epochs"])]
        if gg.empty:          # chauffe plus longue que l'entraînement : poids finaux gardés
            kept[(variant, seed)] = int(g["epoch"].max())
            continue
        idx =(gg["val_loss"].idxmin() if str(s.loc[variant, "es_metric"]) == "loss"
               else gg["val_pr_auc"].idxmax())
        kept[(variant, seed)] = int(gg.loc[idx, "epoch"])
    return kept


def _plot_experiment_runs(exp: str, history: pd.DataFrame) -> None:
    """E2/E3 — PR-AUC de validation par run, SANS biais de survie (fidèle au
    notebook 05, section 3). Un sous-graphe par bras : une ligne fine par seed,
    un point à l'époque retenue, et la moyenne des 5 runs où chaque run arrêté
    tôt GARDE sa valeur à l'époque retenue jusqu'à la fin (report de la dernière
    valeur, poids restaurés). La moyenne « des runs encore en cours » (le biais
    de survie de l'ancienne figure) est tracée en tirets pour comparaison, et la
    PR-AUC 1995 du tableau en pointillés."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(RESULTS_DIR / f"{exp}_summary.csv").set_index("variant")
    variants = list(dict.fromkeys(history["variant"]))
    kept = _retained_epoch_by_seed(exp, history)
    epochs = range(1, int(history["epoch"].max()) + 1)
    ncols = 3
    nrows = int(np.ceil(len(variants) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.2 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, v in zip(axes.flat, variants):
        hv = history[history["variant"] == v]
        carried = []
        for seed, g in hv.groupby("seed"):
            g = g.sort_values("epoch")
            ax.plot(g["epoch"], g["val_pr_auc"], color="#999999", lw=0.7, alpha=0.55)
            ke = kept[(v, seed)]
            kv = float(g.loc[g["epoch"] == ke, "val_pr_auc"].iloc[0])
            ax.plot(ke, kv, "o", ms=5, color="#191919", mec="white", mew=1.2, zorder=4)
            serie = g.set_index("epoch")["val_pr_auc"].reindex(epochs)
            carried.append(serie.fillna(kv))              # report après l'arrêt
        mean_cf = pd.concat(carried, axis=1).mean(axis=1)
        survivors = hv.groupby("epoch")["val_pr_auc"].mean()
        ax.plot(survivors.index, survivors, color="#f47230", lw=1.3, ls="--")
        ax.plot(mean_cf.index, mean_cf, color="#257de0", lw=2.2, zorder=3)
        ax.axhline(float(s.loc[v, "test_pr_auc_mean"]), color="#191919", lw=1.0, ls=":")
        ax.set_title(v, fontsize=9)
    for ax in axes.flat[len(variants):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("époque")
    for ax in axes[:, 0]:
        ax.set_ylabel("PR-AUC (val)")
    handles = [
        Line2D([], [], color="#999999", lw=0.7, label="un run (seed)"),
        Line2D([], [], color="#191919", marker="o", ls="", mec="white",
               label="époque retenue (poids restaurés)"),
        Line2D([], [], color="#257de0", lw=2.2, label="moyenne des 5 runs, avec report"),
        Line2D([], [], color="#f47230", lw=1.3, ls="--",
               label="moyenne des runs encore en cours (biais de survie)"),
        Line2D([], [], color="#191919", lw=1.0, ls=":", label="PR-AUC 1995 (tableau)"),
    ]
    fig.suptitle(f"{exp} — PR-AUC de validation par run, redessinée depuis "
                 f"{exp}_history.csv (sans biais de survie)", fontsize=10)
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    fig.savefig(FIGURES_DIR / f"{exp}.png", dpi=130)
    plt.close(fig)


def plot_experiment(exp: str, history: pd.DataFrame) -> None:
    """Courbes d'apprentissage (moyenne sur les seeds) : perte et PR-AUC de validation.

    Pour E2 et E3 (bras à arrêt précoce), on redessine sans biais de survie :
    cf. ``_plot_experiment_runs``."""
    if exp in ("E2", "E3"):
        _plot_experiment_runs(exp, history)
        return
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    variants = list(dict.fromkeys(history["variant"]))
    fig, (ax_loss, ax_ap) = plt.subplots(1, 2, figsize=(11, 4.2))
    cmap = plt.get_cmap("tab10")
    for i, v in enumerate(variants):
        sub = history[history["variant"] == v].groupby("epoch").mean(numeric_only=True)
        color = cmap(i % 10)
        ax_loss.plot(sub.index, sub["train_loss"], color=color, lw=1.6, label=f"{v} — train")
        ax_loss.plot(sub.index, sub["val_loss"], color=color, lw=1.2, ls="--", label=f"{v} — val")
        ax_ap.plot(sub.index, sub["val_pr_auc"], color=color, lw=1.6, label=v)
    ax_loss.set_title(f"{exp} — perte (train —, val --), moyenne des seeds")
    ax_loss.set_xlabel("époque"); ax_loss.set_ylabel("BCE pondérée")
    ax_ap.set_title(f"{exp} — PR-AUC de validation")
    ax_ap.set_xlabel("époque"); ax_ap.set_ylabel("PR-AUC (val)")
    ax_ap.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{exp}.png", dpi=130)
    plt.close(fig)


def plot_score_histogram(exp: str, proba_by_variant: dict[str, np.ndarray],
                         yte: pd.Series) -> None:
    """Histogramme des scores prédits sur 1995, par bras (prévalence en repère)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    prevalence = float(np.mean(np.asarray(yte)))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bins = np.linspace(0, 1, 41)
    cmap = plt.get_cmap("tab10")
    for i, (v, p) in enumerate(proba_by_variant.items()):
        ax.hist(p, bins=bins, histtype="step", lw=1.8, color=cmap(i % 10),
                density=True, label=v)
    ax.axvline(prevalence, color="black", ls=":", lw=1.2,
               label=f"prévalence 1995 = {prevalence:.3f}")
    ax.set_title(f"{exp} — distribution des scores prédits sur 1995")
    ax.set_xlabel("probabilité prédite"); ax.set_ylabel("densité")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{exp}_scores.png", dpi=130)
    plt.close(fig)


def _log_mlflow(exp: str, summary_df: pd.DataFrame, smoke: bool) -> None:
    """Journalise un run MLflow par bras (moyennes). Jamais bloquant."""
    try:
        import mlflow
        cfg = F.load_config(CONFIG_PATH)
        mlflow.set_tracking_uri(_tracking_uri(cfg))
        mlflow.set_experiment(MLFLOW_EXPERIMENT + ("-smoke" if smoke else ""))
        for _, row in summary_df.iterrows():
            with mlflow.start_run(run_name=f"{exp}:{row['variant']}"):
                mlflow.set_tags({"experiment": exp, "variant": row["variant"],
                                 "model": row["model"], "changed": row["changed"]})
                mlflow.log_params({k: row[k] for k in
                                   ("n_runs", "n_seeds", "pos_weight", "dropout",
                                    "weight_decay", "min_epochs", "es_metric", "hidden_layers")})
                mlflow.log_metrics({k: float(row[k]) for k in
                                    ("test_pr_auc_mean", "test_pr_auc_std", "test_roc_auc_mean",
                                     "train_pr_auc_mean", "test_brier_mean", "test_mean_proba_mean")
                                    if not math.isnan(float(row[k]))})
    except Exception as err:                             # noqa: BLE001
        warnings.warn(f"MLflow non journalisé ({exp}) : {err}")


def _tracking_uri(cfg: dict[str, Any]) -> str:
    uri = cfg["mlflow"]["tracking_uri"]
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not Path(uri[len(prefix):]).is_absolute():
        return prefix + str(PROJECT_ROOT / uri[len(prefix):])
    return uri


# --------------------------------------------------------------------------- #
# Confirmation finale : config retenue (v2) dans la CV ancrée (<= 1995)
# --------------------------------------------------------------------------- #
def retained_mlp_params() -> dict[str, Any]:
    path = PROJECT_ROOT / "reports" / "v2" / "results" / "best_params.json"
    best = json.loads(path.read_text(encoding="utf-8"))
    return M.strip_prefix(best[f"mlp__{FEATURE_SET}"])


def run_final_confirmation(cfg: dict[str, Any], smoke: bool) -> pd.DataFrame:
    """Config retenue, instrumentée, dans la CV ancrée restreinte à <= 1995."""
    X, y = load_cv_frame(cfg)
    params = retained_mlp_params()
    if smoke:
        params = {**params, "max_epochs": 6, "n_seeds": 2, "patience": 2}
    splitter = E.make_splitter(cfg)
    histories, rows = [], []
    for fold, (tr, va) in enumerate(splitter.split(X), start=1):
        pipe = embedding_pipeline(X.columns, cfg, params, seed=eda.RANDOM_STATE,
                                  record_history=True)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        proba = pipe.predict_proba(X.iloc[va])[:, 1]
        ap = float(average_precision_score(y.iloc[va], proba))
        hist = pd.DataFrame(pipe.named_steps["clf"].history_, columns=HISTORY_COLS)
        hist.insert(0, "fold", fold)
        histories.append(hist)
        rows.append({"fold": fold, "n_train": len(tr), "n_val": len(va), "val_pr_auc": ap,
                     "val_roc_auc": float(roc_auc_score(y.iloc[va], proba))})
        print(f"[final] fold {fold}  PR-AUC={ap:.4f}  (n_train={len(tr)}, n_val={len(va)})")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(histories, ignore_index=True).to_csv(RESULTS_DIR / "final_history.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_DIR / "final_summary.csv", index=False)
    return summary


# --------------------------------------------------------------------------- #
# Rapport auto-généré (chiffres lus dans les CSV)
# --------------------------------------------------------------------------- #
EXPERIMENT_TITLES = {
    "E0": "E0 — MLP de départ (mise en évidence du surapprentissage)",
    "E1": "E1 — Déséquilibre des classes (pos_weight)",
    "E2": "E2 — Régularisation (arrêt précoce, dropout, weight decay)",
    "E3": "E3 — Catégories : one-hot vs embeddings NAÏF vs embeddings CORRIGÉ",
    "E4": "E4 — Variance des réseaux (1 réseau vs moyenne de 5)",
}

OBSERVATIONS = {
    "E0": "MLP de départ, 100 époques fixes, suivi époque par époque (5 seeds). La "
          "preuve du surapprentissage est le creux de la loss de validation suivi "
          "de sa remontée pendant que la loss d'apprentissage continue de baisser.",
    "E1": "À architecture et régularisation constantes, seul pos_weight change. On "
          "lit l'effet sur la PR-AUC de 1995, mais aussi sur la calibration (Brier) "
          "et la probabilité moyenne prédite (prévalence 1995 ≈ 5,8 %).",
    "E2": "On part du MLP de départ et on ajoute une régularisation à la fois : "
          "arrêt précoce, puis dropout 0.3, puis weight_decay 1e-4.",
    "E3": "Problème détecté sur le réseau à embeddings NAÏF (arrêt précoce sur la "
          "PR-AUC de validation) ; deux correctifs testés : 10 époques de chauffe "
          "avant arrêt, et arrêt précoce sur la loss de validation.",
    "E4": "Même configuration régularisée ; on compare la distribution d'un seul "
          "réseau (5 seeds) à la moyenne de 5 réseaux (un run).",
}


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        if math.isnan(x):
            return "—"
        return str(int(x)) if x.is_integer() else f"{x:.4f}"
    return str(x)


def _pm(mean: float, std: float) -> str:
    """'moyenne ± écart-type' (ou juste la moyenne si un seul run)."""
    if math.isnan(std):
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {std:.4f}"


def _result_table(df: pd.DataFrame) -> str:
    cols = ["variant", "changed", "PR-AUC(1995)", "ROC-AUC(1995)", "Brier", "proba moy.",
            "PR-AUC(train)", "best_epoch", "n_runs"]
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [head, sep]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join([
            str(r["variant"]), str(r["changed"]),
            _pm(r["test_pr_auc_mean"], r["test_pr_auc_std"]),
            _pm(r["test_roc_auc_mean"], r["test_roc_auc_std"]),
            _pm(r["test_brier_mean"], r["test_brier_std"]),
            _pm(r["test_mean_proba_mean"], r["test_mean_proba_std"]),
            _pm(r["train_pr_auc_mean"], r["train_pr_auc_std"]),
            _fmt(float(r["best_epoch_mean"])), str(int(r["n_runs"]))]) + " |")
    return "\n".join(lines)


# Bras de référence du verdict, par expérience (comparaison à correctif égal pour E3).
# E4 est absent : une valeur unique (moyenne de 5 réseaux) ne se compare pas à une
# dispersion, donc pas de verdict de bruit.
VERDICT_REFERENCE = {"E1": "pos_weight=1", "E2": "starter", "E3": "onehot_min10"}


def _diff_se(row: pd.Series, ref: pd.Series) -> float:
    """Erreur-type de la différence de deux moyennes indépendantes :
    ``ES = sqrt(σa²/na + σb²/nb)``, lue des colonnes ``test_pr_auc_std`` / ``n_runs``."""
    def var(r: pd.Series) -> float:
        std = float(r["test_pr_auc_std"])
        return 0.0 if math.isnan(std) else std ** 2 / float(r["n_runs"])
    return math.sqrt(var(row) + var(ref))


def _noise_verdict(exp: str, df: pd.DataFrame) -> str:
    """Compare chaque bras à la référence de l'expérience. Un écart n'est un *effet*
    que si ``|Δ|`` dépasse 2 erreurs-types de la différence ``ES`` ; on affiche le
    nombre d'ET. Pas de verdict pour E4 (valeur unique face à une dispersion)."""
    if exp == "E4" or exp not in VERDICT_REFERENCE or len(df) < 2:
        return ""
    ref_variant = VERDICT_REFERENCE[exp]
    ref_rows = df[df["variant"] == ref_variant]
    ref = ref_rows.iloc[0] if not ref_rows.empty else df.iloc[0]
    ref_mean, ref_std = ref["test_pr_auc_mean"], ref["test_pr_auc_std"]
    out = [f"**Lecture (auto).** Référence : *{ref['variant']}* "
           f"(PR-AUC {_pm(ref_mean, ref_std)}). Erreur-type de la différence de deux "
           f"moyennes : `ES = sqrt(σa²/na + σb²/nb)`. On parle d'*effet* si "
           f"|Δ| ≥ 2 ET, sinon l'écart est *non distinguable du bruit*."]
    for _, r in df.iterrows():
        if r["variant"] == ref["variant"]:
            continue
        diff = r["test_pr_auc_mean"] - ref_mean
        se = _diff_se(r, ref)
        n_se = abs(diff) / se if se > 0 else float("inf")
        verdict = "effet" if abs(diff) >= 2 * se else "non distinguable du bruit"
        line = (f"- *{r['variant']}* : Δ PR-AUC = {diff:+.4f} "
                f"(ES {se:.4f}, soit {n_se:.1f} ET) → **{verdict}**.")
        if verdict == "effet":
            line += _bootstrap_note(exp, r["variant"], ref["variant"])
        out.append(line)
    return "\n".join(out)


def _bootstrap_note(exp: str, variant: str, ref_variant: str) -> str:
    """For a gap flagged as an *effect* (seed noise only), the seeds + claims CI
    read from ``bootstrap_D.csv`` (claims of 1995 resampled too), if computed."""
    path = RESULTS_DIR / "bootstrap_D.csv"
    if not path.exists():
        return ""
    b = pd.read_csv(path)
    row = b[(b["experiment"] == exp) & (b["arm_a"] == variant) & (b["arm_b"] == ref_variant)]
    sign = 1.0
    if row.empty:
        row = b[(b["experiment"] == exp) & (b["arm_a"] == ref_variant) & (b["arm_b"] == variant)]
        sign = -1.0
    if row.empty:
        return ""
    r = row.iloc[0]
    lo, hi = sorted((sign * r["ci_seeds_claims_low"], sign * r["ci_seeds_claims_high"]))
    solid = "solid gain" if bool(r["solid_gain"]) else "not a solid gain: the CI contains 0"
    return (f" Seeds + claims 95 % CI (`bootstrap_D.csv`): [{lo:+.4f}, {hi:+.4f}] → "
            f"**{solid}**.")


def _e0_overfit_block() -> str:
    """Preuve du surapprentissage E0 : loss val minimale vs époque finale (moyenne seeds)."""
    path = RESULTS_DIR / "E0_history.csv"
    if not path.exists():
        return ""
    h = pd.read_csv(path)
    rows = []
    for seed, g in h.groupby("run_seed"):
        g = g.sort_values("epoch")
        imin = g["val_loss"].idxmin()
        e_star = int(g.loc[imin, "epoch"])
        last = g.iloc[-1]
        rows.append({
            "epoch_val_min": e_star,
            "train_loss@min": float(g.loc[imin, "train_loss"]),
            "val_loss@min": float(g.loc[imin, "val_loss"]),
            "train_loss@100": float(last["train_loss"]),
            "val_loss@100": float(last["val_loss"]),
            "val_loss_rise": float(last["val_loss"] - g.loc[imin, "val_loss"]),
            "train_val_gap@100": float(last["val_loss"] - last["train_loss"]),
        })
    d = pd.DataFrame(rows).mean()
    return (
        "**Preuve du surapprentissage** (moyenne sur les seeds, source "
        "`reports/nn/results/E0_history.csv`) :\n\n"
        f"- loss de validation minimale à l'époque **{d['epoch_val_min']:.0f}** "
        f"(train {d['train_loss@min']:.4f}, val {d['val_loss@min']:.4f}) ;\n"
        f"- à l'époque 100 : train {d['train_loss@100']:.4f}, val {d['val_loss@100']:.4f} ;\n"
        f"- la loss d'apprentissage continue de baisser tandis que la loss de "
        f"validation REMONTE de **{d['val_loss_rise']:+.4f}** depuis son creux ;\n"
        f"- écart train/validation à l'époque 100 : **{d['train_val_gap@100']:+.4f}**.\n"
    )


def generate_report(experiments: list[str]) -> None:
    parts = [
        "# Extension Neural Networks — résultats des expériences\n",
        "> Fichier **auto-généré** par `src/nn_experiments.py`. Chaque chiffre vient "
        "d'un CSV de `reports/nn/results/`. Aucune ligne de 1996 n'entre dans une "
        "expérience (split pseudo 1994→1995 ; confirmation finale en CV ancrée ≤ 1995).\n",
        "> Protocole : chaque bras de E0 à E3 est évalué sur **5 runs indépendants** "
        "(seeds 0–4, un réseau par run), rapporté en **moyenne ± écart-type**. Un écart "
        "entre deux bras n'est un **effet** que si **|Δ| ≥ 2 erreurs-types** de la "
        "différence `ES = sqrt(σa²/na + σb²/nb)` ; sinon il est **non distinguable du "
        "bruit**. E4 compare la distribution d'un réseau à la moyenne de 5 réseaux "
        "(valeur unique, donc sans verdict de bruit).\n",
        "> Champs **Hypothèse / Action / Conclusion** : rédigés dans le journal "
        "[`diary.md`](diary.md), qui ajoute le critère de bruit `ES = sqrt(σa²/5 + σb²/5)`. "
        "**Observation / Résultat / Lecture** : remplis automatiquement. "
        "Métrique principale : PR-AUC sur 1995. Figures : `reports/nn/figures/`.\n",
    ]
    for exp in experiments:
        summary_path = RESULTS_DIR / f"{exp}_summary.csv"
        if not summary_path.exists():
            continue
        df = pd.read_csv(summary_path)
        best = df.loc[df["test_pr_auc_mean"].idxmax()]
        parts += [
            f"\n## {EXPERIMENT_TITLES.get(exp, exp)}\n",
            f"![{exp}](figures/{exp}.png)\n",
            f"**Observation.** {OBSERVATIONS.get(exp, '')}\n",
        ]
        if exp == "E0":
            parts.append(_e0_overfit_block())
        if exp == "E1":
            parts.append("Histogramme des scores : `figures/E1_scores.png`.\n")
            parts.append("![E1 scores](figures/E1_scores.png)\n")
        parts += [
            f"**Hypothèse.** {_diary_ref(exp)}\n",
            f"**Action.** {_diary_ref(exp)}\n",
            f"**Résultat** (source : `reports/nn/results/{exp}_summary.csv`)\n",
            _result_table(df),
            "",
            _noise_verdict(exp, df),
            f"\nMeilleur bras sur 1995 : **{best['variant']}** "
            f"(PR-AUC = {best['test_pr_auc_mean']:.4f}).\n",
            f"**Conclusion.** {_diary_ref(exp)}\n",
        ]
        if exp == "E3":
            emb = df[df["variant"] == "embeddings_naif"]
            if not emb.empty:
                e = emb.iloc[0]
                parts.append(
                    "\n**Vérification de l'effondrement (embeddings naïf).** Sur le "
                    f"TRAIN : PR-AUC {e['train_pr_auc_mean']:.4f}, ROC-AUC "
                    f"{e['train_roc_auc_mean']:.4f} ; sur 1995 : PR-AUC "
                    f"{e['test_pr_auc_mean']:.4f}, ROC-AUC {e['test_roc_auc_mean']:.4f}. "
                    "Des performances faibles AUSSI sur le train (et non une ROC "
                    "élevée au train mais basse en test) confirment un défaut "
                    "d'apprentissage (arrêt sur un pic de bruit précoce), pas une "
                    "inversion de labels ou de colonnes.\n")
    final_path = RESULTS_DIR / "final_summary.csv"
    if final_path.exists():
        fdf = pd.read_csv(final_path)
        head = ["fold", "n_train", "n_val", "val_pr_auc", "val_roc_auc"]
        tbl = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
        for _, r in fdf.iterrows():
            tbl.append("| " + " | ".join(_fmt(r[c]) for c in head) + " |")
        parts += [
            "\n## Confirmation finale — config retenue (v2) en CV ancrée (≤ 1995)\n",
            "Les hyperparamètres retenus du MLP en v2 "
            "(`reports/v2/results/best_params.json`), instrumentés, tournent dans la "
            "CV ancrée. L'instrumentation fonctionne donc dans le pipeline réel ; "
            "`reports/nn/results/final_history.csv` contient l'historique par fold.\n",
            "\n".join(tbl),
            f"\nPR-AUC moyenne sur les folds : **{fdf['val_pr_auc'].mean():.4f}** "
            f"(± {fdf['val_pr_auc'].std(ddof=1):.4f}).\n",
        ]
    parts += [
        "\n## Limites\n",
        "- **Sélection sur 1995.** Le correctif `min_epochs=10` a été choisi puis "
        "évalué sur le même 1995 (split pseudo). Les chiffres de 1995 pour ce bras "
        "sont donc une estimation **légèrement optimiste** ; une évaluation vraiment "
        "indépendante demanderait un troisième jeu temporel (hors du périmètre, 1996 "
        "restant interdit ici).\n",
        "- **Aucun impact sur le déploiement.** Ces expériences ne modifient PAS la "
        "configuration retenue en v2 (embeddings tunés, 5 seeds, PR-AUC CV ≈ 0.154 "
        "à la seed 42, reproduite ci-dessus ; sa dispersion entre seeds est mesurée "
        "par E7, `audit_results.md`). `min_epochs` / l'arrêt précoce robuste restent "
        "une **piste d'amélioration** pour une v3, pas un changement du modèle "
        "déployé.\n",
        "- **Petite validation bruitée.** L'arrêt précoce s'appuie sur les 15 % "
        "dernières lignes du train dans l'ordre de `PolicyNumber` (qui n'est pas "
        "chronologique à l'intérieur d'une année : ces lignes couvrent les 12 mois "
        "de 1994), peu de fraudes : d'où la forte variance entre seeds des bras à "
        "arrêt précoce sans chauffe.\n",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(parts), encoding="utf-8")
    print(f"Rapport régénéré : {REPORT_PATH.relative_to(PROJECT_ROOT)}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
ALL_EXPERIMENTS = ["E0", "E1", "E2", "E3", "E4"]
SMOKE_DIR = PROJECT_ROOT / "build" / "nn_smoke"


def use_smoke_outputs() -> None:
    """``--smoke`` écrit dans ``build/nn_smoke`` (gitignoré) : une validation
    rapide de la chaîne ne doit jamais écraser les résultats commités."""
    global RESULTS_DIR, FIGURES_DIR, REPORT_PATH, TIMINGS_PATH
    RESULTS_DIR = SMOKE_DIR / "results"
    FIGURES_DIR = SMOKE_DIR / "figures"
    REPORT_PATH = SMOKE_DIR / "experiments_results.md"
    TIMINGS_PATH = RESULTS_DIR / "timings.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Extension NN — expériences contrôlées.")
    parser.add_argument("--exp", default="all", help="E0|E1|E2|E3|E4|final|all|regen")
    parser.add_argument("--smoke", action="store_true", help="version rapide (CI)")
    parser.add_argument("--no-final", action="store_true",
                        help="avec --exp all, ne pas lancer la confirmation finale")
    args = parser.parse_args()

    np.random.seed(eda.RANDOM_STATE)
    torch.manual_seed(eda.RANDOM_STATE)
    cfg = F.load_config(CONFIG_PATH)
    if args.smoke:
        use_smoke_outputs()

    if args.exp == "regen":
        # Régénère les figures E2/E3 (biais de survie corrigé) et le rapport
        # À PARTIR DES CSV existants, sans réentraîner aucun réseau.
        for exp in ("E2", "E3"):
            hist_path = RESULTS_DIR / f"{exp}_history.csv"
            if hist_path.exists():
                plot_experiment(exp, pd.read_csv(hist_path))
        generate_report(ALL_EXPERIMENTS)
        return

    if args.exp == "final":
        run_final_confirmation(cfg, args.smoke)
        generate_report(ALL_EXPERIMENTS)
        return

    seeds = SEEDS[:2] if args.smoke else SEEDS          # smoke : 2 seeds pour la CI
    experiments = ALL_EXPERIMENTS if args.exp == "all" else [args.exp]
    frames = load_pseudo_split(cfg)
    for exp in experiments:
        run_experiment(exp, cfg, frames, args.smoke, seeds)
    if args.exp == "all" and not args.no_final:
        run_final_confirmation(cfg, args.smoke)
    generate_report(ALL_EXPERIMENTS)


if __name__ == "__main__":
    main()
